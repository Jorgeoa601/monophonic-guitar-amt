"""
Módulo 3 (OE3): Modelo de Referencia / Baseline Heurístico Determinista.

Metodología:
1. Estima la frecuencia fundamental (f0) trama a trama usando el algoritmo probabilístico
   YIN (`librosa.pyin`) con el mismo `hop_length = 512` y `sr = 22050 Hz` que el CQT.
2. Convierte cada frecuencia f0 detectada (voiced) a su nota MIDI entera redondeada.
3. Aplica la Regla Heurística del Traste Más Bajo (Lowest-Fret Rule):
   Dada la nota MIDI detectada y la afinación estándar de la guitarra
   (E2=40, A2=45, D3=50, G3=55, B3=59, E4=64), busca todas las cuerdas capaces de
   producir esa nota dentro de los trastes 0 al 19, y asigna siempre la combinación
   que utilice el traste más bajo posible (priorizando cuerdas al aire o primeras posiciones).
4. Produce predicciones en el mismo espacio de 121 clases que la CNN y evalúa su desempeño
   sobre el conjunto de prueba independiente (Guitarrista 05 - 30 pistas _solo).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    HOP_LENGTH,
    MAX_FRET,
    MIN_GUITAR_MIDI,
    MAX_GUITAR_MIDI,
    NUM_STRINGS,
    OPEN_STRING_MIDI,
    PROCESSED_DIR,
    PYIN_FMAX_NOTE,
    PYIN_FMIN_NOTE,
    RESULTS_DIR,
    SAMPLE_RATE,
    SILENCE_CLASS_ID,
    STRING_NAMES,
    encode_tab_class,
)
from src.metrics import compute_amt_metrics, compute_string_confusion_matrix, decode_class_array
from src.preprocessing import TrackMetadata, discover_solo_tracks, load_and_normalize_audio


BASELINE_CACHE_PATH: Path = PROCESSED_DIR / "test" / "baseline_pyin_test_predictions.npz"
BASELINE_TRACK_METRICS_CSV: Path = RESULTS_DIR / "baseline_test_tracks.csv"
BASELINE_SUMMARY_CSV: Path = RESULTS_DIR / "baseline_summary.csv"


def lowest_fret_rule(midi_note: int) -> Tuple[Optional[int], Optional[int], int]:
    """
    Regla Heurística del Traste Más Bajo (Lowest-Fret Rule):

    Dada una nota MIDI entera `midi_note` y la afinación estándar
    OPEN_STRING_MIDI = (40, 45, 50, 55, 59, 64), evalúa qué cuerdas `s_idx` in {0..5}
    pueden ejecutar la nota dentro de los trastes [0, 19] y elige la combinación
    que minimiza el número de traste `fret = midi_note - OPEN_STRING_MIDI[s_idx]`.

    Retorna:
        (best_string_idx, best_fret, class_id)
        Si la nota está fuera del rango físico de la guitarra [40, 83], retorna (None, None, 0).
    """
    if midi_note < MIN_GUITAR_MIDI or midi_note > MAX_GUITAR_MIDI:
        return None, None, SILENCE_CLASS_ID

    best_string_idx: Optional[int] = None
    best_fret: Optional[int] = None

    for s_idx, open_midi in enumerate(OPEN_STRING_MIDI):
        fret = midi_note - open_midi
        if 0 <= fret <= MAX_FRET:
            if best_fret is None or fret < best_fret:
                best_fret = fret
                best_string_idx = s_idx

    if best_string_idx is None or best_fret is None:
        return None, None, SILENCE_CLASS_ID

    class_id = encode_tab_class(best_string_idx, best_fret)
    return best_string_idx, best_fret, class_id


def predict_track_baseline_pyin(
    wav_path: Path,
    target_num_frames: int,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
) -> Dict[str, np.ndarray]:
    """
    Ejecuta `librosa.pyin` sobre una pista de audio y aplica la regla del traste más bajo
    trama a trama, garantizando exactamente `target_num_frames` tramas alineadas con el CQT.
    """
    y = load_and_normalize_audio(wav_path, sr=sr)
    fmin_hz = float(librosa.note_to_hz(PYIN_FMIN_NOTE))
    fmax_hz = float(librosa.note_to_hz(PYIN_FMAX_NOTE))

    f0_hz, voiced_flag, voiced_prob = librosa.pyin(
        y=y,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sr,
        hop_length=hop_length,
        frame_length=2048,
    )

    # Ajustar longitud exacta a target_num_frames (tramas del CQT)
    if len(f0_hz) > target_num_frames:
        f0_hz = f0_hz[:target_num_frames]
        voiced_flag = voiced_flag[:target_num_frames]
        voiced_prob = voiced_prob[:target_num_frames]
    elif len(f0_hz) < target_num_frames:
        pad_len = target_num_frames - len(f0_hz)
        f0_hz = np.pad(f0_hz, (0, pad_len), constant_values=np.nan)
        voiced_flag = np.pad(voiced_flag, (0, pad_len), constant_values=False)
        voiced_prob = np.pad(voiced_prob, (0, pad_len), constant_values=0.0)

    pred_class_ids = np.full(target_num_frames, SILENCE_CLASS_ID, dtype=np.int64)
    pred_midi = np.zeros(target_num_frames, dtype=np.int16)

    valid_mask = voiced_flag & np.isfinite(f0_hz) & (f0_hz > 0.0)
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) > 0:
        midi_floats = librosa.hz_to_midi(f0_hz[valid_indices])
        midi_rounded = np.rint(midi_floats).astype(np.int16)

        for idx, m_note in zip(valid_indices, midi_rounded):
            _, _, c_id = lowest_fret_rule(int(m_note))
            pred_class_ids[idx] = c_id
            if c_id > 0:
                pred_midi[idx] = m_note

    return {
        "pred_class_id": pred_class_ids,
        "pred_midi": pred_midi,
        "f0_hz": np.nan_to_num(f0_hz, nan=0.0).astype(np.float32),
        "voiced_prob": voiced_prob.astype(np.float32),
    }


def evaluate_baseline_on_test_set(force: bool = False) -> Dict[str, object]:
    """
    Evalúa el modelo Baseline Heurístico (pYIN + Lowest-Fret Rule) sobre las 30 pistas
    monofónicas del guitarrista de prueba (`05`).

    Guarda:
      - `data/processed/test/baseline_pyin_test_predictions.npz` (caché de predicciones)
      - `results/baseline_test_tracks.csv` (métricas desglosadas por pista)
      - `results/baseline_summary.csv` (métricas globales sobre el conjunto de prueba)
    """
    all_tracks = discover_solo_tracks()
    test_tracks: List[TrackMetadata] = [t for t in all_tracks if t.split == "test"]

    if not test_tracks:
        raise RuntimeError("No se encontraron pistas en la partición 'test' (guitarrista 05).")

    if BASELINE_CACHE_PATH.exists() and not force:
        print(f"Cargando predicciones precalculadas del Baseline desde: {BASELINE_CACHE_PATH}")
        cached = np.load(BASELINE_CACHE_PATH, allow_pickle=False)
        y_true_all = cached["y_true_all"]
        y_pred_all = cached["y_pred_all"]
        df_tracks = pd.read_csv(BASELINE_TRACK_METRICS_CSV)
    else:
        y_true_list: List[np.ndarray] = []
        y_pred_list: List[np.ndarray] = []
        track_rows: List[Dict[str, object]] = []

        print(
            f"Ejecutando Baseline Heurístico (pYIN + Lowest-Fret Rule) en {len(test_tracks)} "
            f"pistas de prueba (Guitarrista 05)..."
        )
        for track in tqdm(test_tracks, desc="Baseline pYIN (Test Set)"):
            if not track.processed_path.exists():
                raise FileNotFoundError(
                    f"Falta el archivo procesado {track.processed_path}. "
                    f"Ejecuta primero `python -m src.preprocessing --all`."
                )

            gt_data = np.load(track.processed_path)
            y_true = gt_data["class_id"]
            n_frames = len(y_true)

            pred_out = predict_track_baseline_pyin(
                track.wav_path, target_num_frames=n_frames
            )
            y_pred = pred_out["pred_class_id"]

            y_true_list.append(y_true)
            y_pred_list.append(y_pred)

            t_metrics = compute_amt_metrics(y_true, y_pred)
            track_rows.append(
                {
                    "track_id": track.track_id,
                    "player_id": track.player_id,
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

        y_true_all = np.concatenate(y_true_list, axis=0)
        y_pred_all = np.concatenate(y_pred_list, axis=0)

        BASELINE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            BASELINE_CACHE_PATH,
            y_true_all=y_true_all,
            y_pred_all=y_pred_all,
        )

        df_tracks = pd.DataFrame(track_rows)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df_tracks.to_csv(BASELINE_TRACK_METRICS_CSV, index=False)

    global_metrics = compute_amt_metrics(y_true_all, y_pred_all)
    cm_counts, cm_norm = compute_string_confusion_matrix(y_true_all, y_pred_all)

    # Calcular exactitud por cada cuerda cuando el Pitch es correcto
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
                "Model": "Baseline Heurístico (pYIN + Lowest-Fret Rule)",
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
    summary_df.to_csv(BASELINE_SUMMARY_CSV, index=False)

    print("\n" + "=" * 78)
    print("FASE 3 — RESULTADOS DEL MODELO BASELINE HEURÍSTICO (TEST SET: GUITARRISTA 05)")
    print("=" * 78)
    print(f"Total tramas evaluadas (30 pistas _solo) : {int(global_metrics['total_frames'])}")
    print(f"Tramas con nota real activa              : {int(global_metrics['true_active_frames'])}")
    print(f"Tramas predichas como activas por pYIN   : {int(global_metrics['pred_active_frames'])}")
    print("-" * 78)
    print(f"1. PITCH METRICS (Nota MIDI sin importar la cuerda):")
    print(f"   - Pitch Precision                     : {global_metrics['pitch_precision'] * 100.0:6.2f}%")
    print(f"   - Pitch Recall                        : {global_metrics['pitch_recall'] * 100.0:6.2f}%")
    print(f"   - Pitch F1-Score                      : {global_metrics['pitch_f1'] * 100.0:6.2f}%")
    print("-" * 78)
    print(f"2. TABLATURE METRICS (Instante, Cuerda y Traste exactos):")
    print(f"   - Tablature Precision                 : {global_metrics['tab_precision'] * 100.0:6.2f}%")
    print(f"   - Tablature Recall                    : {global_metrics['tab_recall'] * 100.0:6.2f}%")
    print(f"   - Tablature F1-Score                  : {global_metrics['tab_f1'] * 100.0:6.2f}%")
    print("-" * 78)
    print(f"3. DESAMBIGUACIÓN DE CUERDA (Cuando la nota MIDI es correcta):")
    print(
        f"   - String Disambiguation Accuracy      : "
        f"{global_metrics['string_disambiguation_accuracy'] * 100.0:6.2f}%"
    )
    for s_name, s_acc in per_string_acc.items():
        print(f"     * {s_name:<15}                   : {s_acc:6.2f}%")
    print("-" * 78)
    print(f"Resumen global guardado en   : {BASELINE_SUMMARY_CSV}")
    print(f"Detalle por pista guardado en: {BASELINE_TRACK_METRICS_CSV}")
    print("=" * 78)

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
        description="Módulo 3 (OE3): Evaluación del Baseline Heurístico (pYIN + Lowest-Fret Rule)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula pYIN sobre las 30 pistas de prueba aunque exista caché.",
    )
    args = parser.parse_args()
    evaluate_baseline_on_test_set(force=args.force)
