"""
Módulo 2 (OE2): Entrenamiento en GPU (CUDA) y Validación de `MonophonicTabCNN`.

Características:
1. Fija semillas aleatorias (`SEED = 42`) para reproducibilidad científica.
2. Verifica y utiliza aceleración por hardware en GPU NVIDIA (CUDA).
3. Entrena con optimizador `Adam`, planificador `ReduceLROnPlateau` y función de pérdida
   `CrossEntropyLoss` (sobre las 121 clases del diapasón con regularización multitarea
   en cuerda y altura MIDI).
4. Guarda el mejor checkpoint según el desempeño en validación (`models/best_tab_cnn.pt`)
   y exporta el historial completo por época en `results/training_history.csv`.
5. Evalúa el mejor modelo sobre el guitarrista de prueba (`05`) guardando las predicciones
   y métricas detalladas.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    LEARNING_RATE,
    PROCESSED_DIR,
    RESULTS_DIR,
    SEED,
    STRING_NAMES,
    TRAINING_HISTORY_CSV,
    WEIGHT_DECAY,
    NUM_STRINGS,
)
from src.dataset import GuitarSetTabDataset, create_dataloaders
from src.metrics import compute_amt_metrics, compute_string_confusion_matrix, decode_class_array
from src.model import MonophonicTabCNN, count_trainable_parameters


CNN_TEST_CACHE_PATH: Path = PROCESSED_DIR / "test" / "cnn_test_predictions.npz"
CNN_TRACK_METRICS_CSV: Path = RESULTS_DIR / "cnn_test_tracks.csv"
CNN_SUMMARY_CSV: Path = RESULTS_DIR / "cnn_summary.csv"


def set_random_seeds(seed: int = SEED) -> None:
    """Fija las semillas de Python, NumPy y PyTorch (CPU y GPU) para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_dataset_tracks(
    model: MonophonicTabCNN,
    dataset: GuitarSetTabDataset,
    device: torch.device,
    batch_size: int = 1024,
    temporal_smooth_kernel: int = 5,
) -> Tuple[np.ndarray, float]:
    """
    Realiza la inferencia sobre un `GuitarSetTabDataset` completo pista por pista,
    calculando la pérdida de entropía cruzada en las 121 clases y aplicando un filtro
    de suavizado temporal de probabilidades (`avg_pool1d` de ventana corta) dentro de
    cada pista para evitar saltos espurios de una sola trama (~23 ms).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    n_total = len(dataset)
    all_joint_probs = np.zeros((n_total, 121), dtype=np.float32)
    total_loss = 0.0
    total_count = 0

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        win_batch = torch.from_numpy(dataset.windows[start:end]).unsqueeze(1).to(device)
        y_tab_batch = torch.from_numpy(dataset.class_ids[start:end]).to(device)

        out = model(win_batch, return_aux=True)
        assert isinstance(out, dict)
        loss = criterion(out["tab_logits"], y_tab_batch)

        bs = end - start
        total_loss += float(loss.item()) * bs
        total_count += bs

        joint_scores = model.compute_joint_class_logits(win_batch)
        joint_probs = F.softmax(joint_scores, dim=-1)
        all_joint_probs[start:end] = joint_probs.cpu().numpy()

    avg_loss = total_loss / max(1, total_count)

    # Decodificación por pista con suavizado temporal corto (sin cruzar bordes de pista)
    y_pred = np.zeros(n_total, dtype=np.int64)
    pad = temporal_smooth_kernel // 2

    for _, s_idx, e_idx in dataset.track_slices:
        track_probs = torch.from_numpy(all_joint_probs[s_idx:e_idx]).T.unsqueeze(0)  # (1, 121, T)
        if temporal_smooth_kernel > 1 and (e_idx - s_idx) >= temporal_smooth_kernel:
            padded_probs = F.pad(track_probs, (pad, pad), mode="replicate")
            smoothed_probs = F.avg_pool1d(
                padded_probs, kernel_size=temporal_smooth_kernel, stride=1
            )
        else:
            smoothed_probs = track_probs

        y_pred[s_idx:e_idx] = smoothed_probs.squeeze(0).argmax(dim=0).numpy()

    return y_pred, avg_loss


def train_cnn_model(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> Dict[str, object]:
    """
    Entrena la red `MonophonicTabCNN` sobre los guitarristas 00..03 y selecciona el
    mejor modelo según el desempeño en validación sobre el guitarrista 04.
    """
    set_random_seeds(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 80)
    print("FASE 4 — ENTRENAMIENTO DE MONOPHONIC TABCNN EN PYTORCH")
    print("=" * 80)
    print(f"Dispositivo de cómputo activo : {device} ({gpu_name})")

    train_loader, _, _, train_ds, val_ds, test_ds = create_dataloaders(batch_size=batch_size)
    print(f"Tramas de Entrenamiento (00-03): {len(train_ds):,d} ({len(train_ds.track_slices)} pistas)")
    print(f"Tramas de Validación    (04)   : {len(val_ds):,d} ({len(val_ds.track_slices)} pistas)")
    print(f"Tramas de Prueba Ciega  (05)   : {len(test_ds):,d} ({len(test_ds.track_slices)} pistas)")

    model = MonophonicTabCNN(dropout_rate=DROPOUT_RATE).to(device)
    n_params = count_trainable_parameters(model)
    print(f"Parámetros entrenables CNN     : {n_params:,d}")
    print("-" * 80)

    criterion_tab = nn.CrossEntropyLoss(label_smoothing=0.02)
    criterion_str = nn.CrossEntropyLoss(label_smoothing=0.02)
    criterion_pit = nn.CrossEntropyLoss(label_smoothing=0.02)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_val_tab_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows: List[Dict[str, float]] = []

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()

        running_tab_loss = 0.0
        running_correct = 0
        running_total = 0

        for x_batch, y_tab, y_str, y_pit in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_tab = y_tab.to(device, non_blocking=True)
            y_str = y_str.to(device, non_blocking=True)
            y_pit = y_pit.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            out = model(x_batch, return_aux=True)
            assert isinstance(out, dict)

            loss_tab = criterion_tab(out["tab_logits"], y_tab)
            loss_str = criterion_str(out["string_logits"], y_str)
            loss_pit = criterion_pit(out["pitch_logits"], y_pit)
            loss = loss_tab + (0.35 * loss_str) + (0.35 * loss_pit)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = x_batch.size(0)
            running_tab_loss += float(loss_tab.item()) * bs
            preds = out["tab_logits"].argmax(dim=-1)
            running_correct += int((preds == y_tab).sum().item())
            running_total += bs

        train_loss = running_tab_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)

        # Evaluación en el conjunto de validación (Guitarrista 04)
        val_preds, val_loss = predict_dataset_tracks(model, val_ds, device=device)
        val_metrics = compute_amt_metrics(val_ds.class_ids, val_preds)

        val_acc = val_metrics["overall_frame_accuracy"]
        val_pitch_f1 = val_metrics["pitch_f1"]
        val_tab_f1 = val_metrics["tab_f1"]
        val_str_disamb = val_metrics["string_disambiguation_accuracy"]

        scheduler.step(val_tab_f1)
        current_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.time() - t0

        is_best = val_tab_f1 > best_val_tab_f1
        if is_best:
            best_val_tab_f1 = val_tab_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                },
                BEST_MODEL_PATH,
            )
            marker = "* [MEJOR CHECKPOINT]"
        else:
            epochs_without_improvement += 1
            marker = ""

        print(
            f"Época {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:5.2f}% | "
            f"Val Pitch F1: {val_pitch_f1*100:5.2f}% | "
            f"Val Tab F1: {val_tab_f1*100:5.2f}% | "
            f"Val StrDisamb: {val_str_disamb*100:5.2f}% {marker}"
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_acc": round(train_acc * 100.0, 3),
                "val_acc": round(val_acc * 100.0, 3),
                "val_pitch_f1": round(val_pitch_f1 * 100.0, 3),
                "val_tab_f1": round(val_tab_f1 * 100.0, 3),
                "val_string_disamb_acc": round(val_str_disamb * 100.0, 3),
                "lr": current_lr,
            }
        )

        pd.DataFrame(history_rows).to_csv(TRAINING_HISTORY_CSV, index=False)

        if epochs_without_improvement >= patience:
            print(
                f"\nEarly Stopping activado en la época {epoch} "
                f"(sin mejora en Val Tab F1 durante {patience} épocas)."
            )
            break

    print("-" * 80)
    print(
        f"Entrenamiento finalizado. Mejor época: {best_epoch} "
        f"(Val Tab F1 = {best_val_tab_f1 * 100.0:.2f}%)"
    )
    print(f"Mejor modelo guardado en     : {BEST_MODEL_PATH}")
    print(f"Historial exportado en       : {TRAINING_HISTORY_CSV}")
    print("=" * 80)

    return evaluate_cnn_on_test_set(test_ds=test_ds, device=device)


@torch.no_grad()
def evaluate_cnn_on_test_set(
    test_ds: GuitarSetTabDataset | None = None,
    device: torch.device | None = None,
) -> Dict[str, object]:
    """
    Carga el mejor checkpoint `models/best_tab_cnn.pt` y lo evalúa sobre las 30 pistas
    monofónicas del guitarrista de prueba (`05`).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if test_ds is None:
        test_ds = GuitarSetTabDataset(split="test", augment=False)

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el checkpoint entrenado en {BEST_MODEL_PATH}."
        )

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
    model = MonophonicTabCNN(dropout_rate=DROPOUT_RATE).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_pred_all, test_loss = predict_dataset_tracks(model, test_ds, device=device)
    y_true_all = test_ds.class_ids

    # Guardar predicciones en caché para la Fase 5
    CNN_TEST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CNN_TEST_CACHE_PATH,
        y_true_all=y_true_all,
        y_pred_all=y_pred_all,
    )

    # Métricas por pista en el conjunto de prueba
    track_rows: List[Dict[str, object]] = []
    for track_id, s_idx, e_idx in test_ds.track_slices:
        t_metrics = compute_amt_metrics(y_true_all[s_idx:e_idx], y_pred_all[s_idx:e_idx])
        track_rows.append(
            {
                "track_id": track_id,
                "player_id": track_id.split("_")[0],
                "num_frames": int(t_metrics["total_frames"]),
                "active_frames": int(t_metrics["true_active_frames"]),
                "pitch_precision": round(t_metrics["pitch_precision"] * 100.0, 2),
                "pitch_recall": round(t_metrics["pitch_recall"] * 100.0, 2),
                "pitch_f1": round(t_metrics["pitch_f1"] * 100.0, 2),
                "tab_precision": round(t_metrics["tab_precision"] * 100.0, 2),
                "tab_recall": round(t_metrics["tab_recall"] * 100.0, 2),
                "tab_f1": round(t_metrics["tab_f1"] * 100.0, 2),
                "string_disambiguation_acc": round(
                    t_metrics["string_disambiguation_accuracy"] * 100.0, 2
                ),
            }
        )
    pd.DataFrame(track_rows).to_csv(CNN_TRACK_METRICS_CSV, index=False)

    global_metrics = compute_amt_metrics(y_true_all, y_pred_all)
    cm_counts, cm_norm = compute_string_confusion_matrix(y_true_all, y_pred_all)

    true_dec = decode_class_array(y_true_all)
    pred_dec = decode_class_array(y_pred_all)
    pitch_ok = (
        true_dec["active"]
        & pred_dec["active"]
        & (true_dec["midi_note"] == pred_dec["midi_note"])
    )

    per_string_acc: Dict[str, float] = {}
    for s_idx in range(NUM_STRINGS):
        s_mask = pitch_ok & (true_dec["string_idx"] == s_idx)
        n_s = int(np.sum(s_mask))
        if n_s > 0:
            acc_s = float(np.mean(pred_dec["string_idx"][s_mask] == s_idx) * 100.0)
        else:
            acc_s = 0.0
        per_string_acc[STRING_NAMES[s_idx]] = acc_s

    summary_df = pd.DataFrame(
        [
            {
                "Model": "MonophonicTabCNN (Propuesto - CQT 192x9)",
                "Pitch_Precision_%": round(global_metrics["pitch_precision"] * 100.0, 2),
                "Pitch_Recall_%": round(global_metrics["pitch_recall"] * 100.0, 2),
                "Pitch_F1_%": round(global_metrics["pitch_f1"] * 100.0, 2),
                "Tab_Precision_%": round(global_metrics["tab_precision"] * 100.0, 2),
                "Tab_Recall_%": round(global_metrics["tab_recall"] * 100.0, 2),
                "Tab_F1_%": round(global_metrics["tab_f1"] * 100.0, 2),
                "String_Disambiguation_Acc_%": round(
                    global_metrics["string_disambiguation_accuracy"] * 100.0, 2
                ),
                "Voicing_Acc_%": round(global_metrics["voicing_accuracy"] * 100.0, 2),
                "Overall_Frame_Acc_%": round(
                    global_metrics["overall_frame_accuracy"] * 100.0, 2
                ),
            }
        ]
    )
    summary_df.to_csv(CNN_SUMMARY_CSV, index=False)

    print("\n" + "=" * 80)
    print("FASE 4 — EVALUACIÓN DE MONOPHONIC TABCNN EN TEST SET (GUITARRISTA 05)")
    print("=" * 80)
    print(f"Checkpoint evaluado (Época {checkpoint['epoch']}) : {BEST_MODEL_PATH.name}")
    print(f"Test Loss (121 clases)                   : {test_loss:.4f}")
    print("-" * 80)
    print("1. PITCH METRICS (Nota MIDI sin importar la cuerda):")
    print(f"   - Pitch Precision                     : {global_metrics['pitch_precision'] * 100.0:6.2f}%")
    print(f"   - Pitch Recall                        : {global_metrics['pitch_recall'] * 100.0:6.2f}%")
    print(f"   - Pitch F1-Score                      : {global_metrics['pitch_f1'] * 100.0:6.2f}%")
    print("-" * 80)
    print("2. TABLATURE METRICS (Instante, Cuerda y Traste exactos):")
    print(f"   - Tablature Precision                 : {global_metrics['tab_precision'] * 100.0:6.2f}%")
    print(f"   - Tablature Recall                    : {global_metrics['tab_recall'] * 100.0:6.2f}%")
    print(f"   - Tablature F1-Score                  : {global_metrics['tab_f1'] * 100.0:6.2f}%")
    print("-" * 80)
    print("3. DESAMBIGUACIÓN DE CUERDA (Cuando la nota MIDI es correcta):")
    print(
        f"   - String Disambiguation Accuracy      : "
        f"{global_metrics['string_disambiguation_accuracy'] * 100.0:6.2f}%"
    )
    for s_name, s_acc in per_string_acc.items():
        print(f"     * {s_name:<15}                   : {s_acc:6.2f}%")
    print("-" * 80)
    print(f"Resumen CNN guardado en      : {CNN_SUMMARY_CSV}")
    print(f"Detalle por pista guardado en: {CNN_TRACK_METRICS_CSV}")
    print("=" * 80)

    return {
        "global_metrics": global_metrics,
        "cm_counts": cm_counts,
        "cm_norm": cm_norm,
        "per_string_acc": per_string_acc,
        "y_true_all": y_true_all,
        "y_pred_all": y_pred_all,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Módulo 2 (OE2): Entrenamiento y evaluación en GPU de MonophonicTabCNN."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Número máximo de épocas.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Tamaño de lote.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Tasa de aprendizaje.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Solo evalúa el checkpoint existente en models/best_tab_cnn.pt sin reentrenar.",
    )
    args = parser.parse_args()

    if args.eval_only:
        evaluate_cnn_on_test_set()
    else:
        train_cnn_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
