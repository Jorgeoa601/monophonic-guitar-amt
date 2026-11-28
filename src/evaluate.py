"""
Módulo 4 (OE4): Evaluación Experimental Comparativa y Generación de Tablas y Gráficos (300 DPI).

Ejecuta la comparación formal entre:
  1. Baseline Heurístico (`librosa.pyin` + Lowest-Fret Rule)
  2. Red Neuronal Convolucional Propuesta (`MonophonicTabCNN` sobre CQT 192x9)
sobre el conjunto de prueba independiente (Guitarrista 05 - 30 pistas _solo, 39,380 tramas).

Salidas generadas en `results/`:
  - `metrics_comparison.csv` y `metrics_comparison.md` (Tablas globales, por cuerda, por estilo
    musical y pruebas de significancia estadística pareadas t-test y Wilcoxon).
  - `per_string_comparison.csv` (Desambiguación desglosada por cuerda 1 a 6).
  - `per_style_comparison.csv` (Desempeño por género/estilo musical en GuitarSet).
  - `cnn_learning_curves.png` (300 DPI: Loss y Accuracy Train vs. Val + F1 en validación).
  - `string_confusion_matrices.png` (300 DPI: Matrices de confusión 6x6 CNN vs. Baseline).
  - `metrics_bar_comparison.png` (300 DPI: Comparación gráfica de métricas globales).
  - `qualitative_tab_comparison_test.png` (300 DPI: Comparación visual Ground-Truth vs. CNN vs. Baseline).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.baseline import BASELINE_CACHE_PATH, BASELINE_TRACK_METRICS_CSV, evaluate_baseline_on_test_set
from src.config import (
    FIGURE_DPI,
    METRICS_COMPARISON_CSV,
    METRICS_COMPARISON_MD,
    NUM_STRINGS,
    RESULTS_DIR,
    STRING_NAMES,
    TRAINING_HISTORY_CSV,
)
from src.metrics import (
    compute_amt_metrics,
    compute_string_confusion_matrix,
    decode_class_array,
)
from src.preprocessing import discover_solo_tracks, plot_cqt_and_tablature_sample, process_single_track
from src.train import CNN_TEST_CACHE_PATH, CNN_TRACK_METRICS_CSV, evaluate_cnn_on_test_set


PER_STRING_CSV: Path = RESULTS_DIR / "per_string_comparison.csv"
PER_STYLE_CSV: Path = RESULTS_DIR / "per_style_comparison.csv"

LEARNING_CURVES_PNG: Path = RESULTS_DIR / "cnn_learning_curves.png"
CONFUSION_MATRICES_PNG: Path = RESULTS_DIR / "string_confusion_matrices.png"
METRICS_BAR_PNG: Path = RESULTS_DIR / "metrics_bar_comparison.png"
QUALITATIVE_TEST_PNG: Path = RESULTS_DIR / "qualitative_tab_comparison_test.png"


def _extract_genre_prefix(track_id: str) -> str:
    """
    Extrae el género musical desde el identificador de pista de GuitarSet:
    ej. '05_BN1-129-Eb_solo' -> 'Bossa Nova (BN)'
    """
    style_part = track_id.split("_")[1] if "_" in track_id else track_id
    prefix = "".join(ch for ch in style_part.split("-")[0] if ch.isalpha())
    mapping = {
        "BN": "Bossa Nova (BN)",
        "Funk": "Funk",
        "Jazz": "Jazz",
        "Rock": "Rock",
        "SS": "Singer-Songwriter (SS)",
    }
    return mapping.get(prefix, prefix)


def load_or_compute_test_predictions() -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Carga las predicciones en el conjunto de prueba (`05`) tanto del Baseline como de la CNN.
    Si alguna no existe en caché, invoca su evaluación correspondiente.
    """
    if not BASELINE_CACHE_PATH.exists() or not BASELINE_TRACK_METRICS_CSV.exists():
        evaluate_baseline_on_test_set(force=False)
    if not CNN_TEST_CACHE_PATH.exists() or not CNN_TRACK_METRICS_CSV.exists():
        evaluate_cnn_on_test_set()

    base_npz = np.load(BASELINE_CACHE_PATH)
    cnn_npz = np.load(CNN_TEST_CACHE_PATH)

    y_true = cnn_npz["y_true_all"]
    y_pred_base = base_npz["y_pred_all"]
    y_pred_cnn = cnn_npz["y_pred_all"]

    df_base_tracks = pd.read_csv(BASELINE_TRACK_METRICS_CSV)
    df_cnn_tracks = pd.read_csv(CNN_TRACK_METRICS_CSV)

    return y_true, y_pred_base, y_pred_cnn, df_base_tracks, df_cnn_tracks


def build_comparison_tables(
    y_true: np.ndarray,
    y_pred_base: np.ndarray,
    y_pred_cnn: np.ndarray,
    df_base_tracks: pd.DataFrame,
    df_cnn_tracks: pd.DataFrame,
) -> Dict[str, object]:
    """
    Construye las tablas comparativas globales, por cuerda, por estilo musical y pruebas
    estadísticas pareadas sobre las 30 pistas del guitarrista de prueba (05).
    """
    m_base = compute_amt_metrics(y_true, y_pred_base)
    m_cnn = compute_amt_metrics(y_true, y_pred_cnn)

    # 1. Tabla principal comparativa
    global_rows = [
        {
            "Modelo": "Baseline Heurístico (pYIN + Lowest-Fret Rule)",
            "Pitch Precision (%)": round(m_base["pitch_precision"] * 100.0, 2),
            "Pitch Recall (%)": round(m_base["pitch_recall"] * 100.0, 2),
            "Pitch F1-Score (%)": round(m_base["pitch_f1"] * 100.0, 2),
            "Tablature Precision (%)": round(m_base["tab_precision"] * 100.0, 2),
            "Tablature Recall (%)": round(m_base["tab_recall"] * 100.0, 2),
            "Tablature F1-Score (%)": round(m_base["tab_f1"] * 100.0, 2),
            "String Disambiguation Acc. (%)": round(
                m_base["string_disambiguation_accuracy"] * 100.0, 2
            ),
            "Overall Frame Acc. (%)": round(m_base["overall_frame_accuracy"] * 100.0, 2),
        },
        {
            "Modelo": "MonophonicTabCNN (Propuesto - CQT 192x9)",
            "Pitch Precision (%)": round(m_cnn["pitch_precision"] * 100.0, 2),
            "Pitch Recall (%)": round(m_cnn["pitch_recall"] * 100.0, 2),
            "Pitch F1-Score (%)": round(m_cnn["pitch_f1"] * 100.0, 2),
            "Tablature Precision (%)": round(m_cnn["tab_precision"] * 100.0, 2),
            "Tablature Recall (%)": round(m_cnn["tab_recall"] * 100.0, 2),
            "Tablature F1-Score (%)": round(m_cnn["tab_f1"] * 100.0, 2),
            "String Disambiguation Acc. (%)": round(
                m_cnn["string_disambiguation_accuracy"] * 100.0, 2
            ),
            "Overall Frame Acc. (%)": round(m_cnn["overall_frame_accuracy"] * 100.0, 2),
        },
        {
            "Modelo": "Diferencia Absoluta (CNN - Baseline) [pp]",
            "Pitch Precision (%)": round(
                (m_cnn["pitch_precision"] - m_base["pitch_precision"]) * 100.0, 2
            ),
            "Pitch Recall (%)": round(
                (m_cnn["pitch_recall"] - m_base["pitch_recall"]) * 100.0, 2
            ),
            "Pitch F1-Score (%)": round(
                (m_cnn["pitch_f1"] - m_base["pitch_f1"]) * 100.0, 2
            ),
            "Tablature Precision (%)": round(
                (m_cnn["tab_precision"] - m_base["tab_precision"]) * 100.0, 2
            ),
            "Tablature Recall (%)": round(
                (m_cnn["tab_recall"] - m_base["tab_recall"]) * 100.0, 2
            ),
            "Tablature F1-Score (%)": round(
                (m_cnn["tab_f1"] - m_base["tab_f1"]) * 100.0, 2
            ),
            "String Disambiguation Acc. (%)": round(
                (
                    m_cnn["string_disambiguation_accuracy"]
                    - m_base["string_disambiguation_accuracy"]
                )
                * 100.0,
                2,
            ),
            "Overall Frame Acc. (%)": round(
                (m_cnn["overall_frame_accuracy"] - m_base["overall_frame_accuracy"])
                * 100.0,
                2,
            ),
        },
    ]
    df_global = pd.DataFrame(global_rows)
    df_global.to_csv(METRICS_COMPARISON_CSV, index=False)

    # 2. Tabla desglosada por cuerda (1 a 6)
    true_dec = decode_class_array(y_true)
    base_dec = decode_class_array(y_pred_base)
    cnn_dec = decode_class_array(y_pred_cnn)

    base_pitch_ok = (
        true_dec["active"]
        & base_dec["active"]
        & (true_dec["midi_note"] == base_dec["midi_note"])
    )
    cnn_pitch_ok = (
        true_dec["active"]
        & cnn_dec["active"]
        & (true_dec["midi_note"] == cnn_dec["midi_note"])
    )

    per_string_rows: List[Dict[str, object]] = []
    # Ordenar de Cuerda 1 (E4, idx=5) a Cuerda 6 (E2, idx=0) o de 6 a 1
    for s_idx in reversed(range(NUM_STRINGS)):
        s_true_mask = true_dec["active"] & (true_dec["string_idx"] == s_idx)
        n_total_string = int(np.sum(s_true_mask))

        # Tab Recall en esta cuerda (acierto exacto cuerda+traste sobre el total de tramas reales de la cuerda)
        base_tab_recall_s = (
            float(np.mean(y_pred_base[s_true_mask] == y_true[s_true_mask]) * 100.0)
            if n_total_string > 0
            else 0.0
        )
        cnn_tab_recall_s = (
            float(np.mean(y_pred_cnn[s_true_mask] == y_true[s_true_mask]) * 100.0)
            if n_total_string > 0
            else 0.0
        )

        # String Disambiguation Accuracy (acierto de cuerda dado que el Pitch MIDI es correcto)
        b_mask = base_pitch_ok & (true_dec["string_idx"] == s_idx)
        c_mask = cnn_pitch_ok & (true_dec["string_idx"] == s_idx)

        base_disamb_s = (
            float(np.mean(base_dec["string_idx"][b_mask] == s_idx) * 100.0)
            if np.any(b_mask)
            else 0.0
        )
        cnn_disamb_s = (
            float(np.mean(cnn_dec["string_idx"][c_mask] == s_idx) * 100.0)
            if np.any(c_mask)
            else 0.0
        )

        per_string_rows.append(
            {
                "Cuerda": STRING_NAMES[s_idx],
                "Tramas Activas (Test)": n_total_string,
                "Baseline String Disamb. (%)": round(base_disamb_s, 2),
                "CNN String Disamb. (%)": round(cnn_disamb_s, 2),
                "Delta Disamb. (pp)": round(cnn_disamb_s - base_disamb_s, 2),
                "Baseline Tab Recall (%)": round(base_tab_recall_s, 2),
                "CNN Tab Recall (%)": round(cnn_tab_recall_s, 2),
                "Delta Tab Recall (pp)": round(cnn_tab_recall_s - base_tab_recall_s, 2),
            }
        )

    df_per_string = pd.DataFrame(per_string_rows)
    df_per_string.to_csv(PER_STRING_CSV, index=False)

    # 3. Tabla desglosada por estilo musical sobre las 30 pistas de prueba
    merged_tracks = pd.merge(
        df_base_tracks,
        df_cnn_tracks,
        on=["track_id", "player_id", "num_frames", "active_frames"],
        suffixes=("_base", "_cnn"),
    )
    merged_tracks["Estilo Musical"] = merged_tracks["track_id"].apply(_extract_genre_prefix)

    style_rows: List[Dict[str, object]] = []
    for style_name, grp in merged_tracks.groupby("Estilo Musical"):
        style_rows.append(
            {
                "Estilo Musical": style_name,
                "Pistas (Test)": len(grp),
                "Baseline Pitch F1 (%)": round(float(grp["pitch_f1_base"].mean()), 2),
                "CNN Pitch F1 (%)": round(float(grp["pitch_f1_cnn"].mean()), 2),
                "Baseline Tab F1 (%)": round(float(grp["tab_f1_base"].mean()), 2),
                "CNN Tab F1 (%)": round(float(grp["tab_f1_cnn"].mean()), 2),
                "Baseline String Disamb. (%)": round(
                    float(grp["string_disambiguation_acc_base"].mean()), 2
                ),
                "CNN String Disamb. (%)": round(
                    float(grp["string_disambiguation_acc_cnn"].mean()), 2
                ),
            }
        )
    df_per_style = pd.DataFrame(style_rows)
    df_per_style.to_csv(PER_STYLE_CSV, index=False)

    # 4. Pruebas de significancia estadística pareadas (N = 30 pistas en Test Set)
    t_stat_tab, p_val_t_tab = stats.ttest_rel(
        merged_tracks["tab_f1_cnn"], merged_tracks["tab_f1_base"]
    )
    w_stat_tab, p_val_w_tab = stats.wilcoxon(
        merged_tracks["tab_f1_cnn"], merged_tracks["tab_f1_base"]
    )

    t_stat_str, p_val_t_str = stats.ttest_rel(
        merged_tracks["string_disambiguation_acc_cnn"],
        merged_tracks["string_disambiguation_acc_base"],
    )
    w_stat_str, p_val_w_str = stats.wilcoxon(
        merged_tracks["string_disambiguation_acc_cnn"],
        merged_tracks["string_disambiguation_acc_base"],
    )

    stats_summary = {
        "n_tracks": len(merged_tracks),
        "tab_f1_base_mean": float(merged_tracks["tab_f1_base"].mean()),
        "tab_f1_base_std": float(merged_tracks["tab_f1_base"].std()),
        "tab_f1_cnn_mean": float(merged_tracks["tab_f1_cnn"].mean()),
        "tab_f1_cnn_std": float(merged_tracks["tab_f1_cnn"].std()),
        "t_stat_tab": float(t_stat_tab),
        "p_val_t_tab": float(p_val_t_tab),
        "w_stat_tab": float(w_stat_tab),
        "p_val_w_tab": float(p_val_w_tab),
        "str_base_mean": float(merged_tracks["string_disambiguation_acc_base"].mean()),
        "str_base_std": float(merged_tracks["string_disambiguation_acc_base"].std()),
        "str_cnn_mean": float(merged_tracks["string_disambiguation_acc_cnn"].mean()),
        "str_cnn_std": float(merged_tracks["string_disambiguation_acc_cnn"].std()),
        "t_stat_str": float(t_stat_str),
        "p_val_t_str": float(p_val_t_str),
        "w_stat_str": float(w_stat_str),
        "p_val_w_str": float(p_val_w_str),
    }

    # Exportar reporte Markdown listo para copiar en los Capítulos de Resultados y Discusión
    md_content = f"""# Resultados Experimentales Comparativos — Sistema AMT Monofónico a Tablatura (CINF200)

**Conjunto de Prueba Independiente (*Player-Split*):** Guitarrista `05` (30 pistas monofónicas `*_solo`, 39,380 tramas temporales, ~15.2 minutos de audio no visto en entrenamiento ni validación).

---

## 1. Tabla Comparativa Global de Métricas (CNN vs. Baseline Heurístico)

{df_global.to_markdown(index=False)}

---

## 2. Desempeño de Desambiguación Tímbrica por Cuerda (Cuerdas 1 a 6)

{df_per_string.to_markdown(index=False)}

---

## 3. Desempeño Comparativo por Estilo Musical (Promedio sobre las 30 pistas de prueba)

{df_per_style.to_markdown(index=False)}

---

## 4. Validación Estadística de la Hipótesis de Investigación ($N = 30$ pistas pareadas)

- **Tablature F1-Score por pista (Media ± DE):**
  - Baseline Heurístico (`pYIN` + *Lowest-Fret Rule*): `{stats_summary['tab_f1_base_mean']:.2f}% ± {stats_summary['tab_f1_base_std']:.2f}%`
  - `MonophonicTabCNN` (Propuesto): `{stats_summary['tab_f1_cnn_mean']:.2f}% ± {stats_summary['tab_f1_cnn_std']:.2f}%`
  - *Prueba $t$ de Student pareada:* $t = {stats_summary['t_stat_tab']:.4f}$, $p = {stats_summary['p_val_t_tab']:.4e}$
  - *Prueba de rangos con signo de Wilcoxon:* $W = {stats_summary['w_stat_tab']:.1f}$, $p = {stats_summary['p_val_w_tab']:.4e}$
- **String Disambiguation Accuracy por pista (Media ± DE):**
  - Baseline Heurístico: `{stats_summary['str_base_mean']:.2f}% ± {stats_summary['str_base_std']:.2f}%`
  - `MonophonicTabCNN`: `{stats_summary['str_cnn_mean']:.2f}% ± {stats_summary['str_cnn_std']:.2f}%`
  - *Prueba $t$ de Student pareada:* $t = {stats_summary['t_stat_str']:.4f}$, $p = {stats_summary['p_val_t_str']:.4e}$
  - *Prueba de rangos con signo de Wilcoxon:* $W = {stats_summary['w_stat_str']:.1f}$, $p = {stats_summary['p_val_w_str']:.4e}$
"""
    METRICS_COMPARISON_MD.write_text(md_content, encoding="utf-8")

    return {
        "df_global": df_global,
        "df_per_string": df_per_string,
        "df_per_style": df_per_style,
        "stats_summary": stats_summary,
    }


def plot_learning_curves(output_path: Path = LEARNING_CURVES_PNG) -> Path:
    """
    Genera la figura a 300 DPI de las curvas de aprendizaje de la CNN:
      - Panel izquierdo: Pérdida (Cross-Entropy Loss) en Entrenamiento vs. Validación.
      - Panel derecho: Exactitud (Train vs. Val Accuracy) y evolución de Val Tab F1 / String Disambiguation.
    """
    df_hist = pd.read_csv(TRAINING_HISTORY_CSV)
    best_idx = int(df_hist["val_tab_f1"].idxmax())
    best_epoch = int(df_hist.loc[best_idx, "epoch"])
    best_tab_f1 = float(df_hist.loc[best_idx, "val_tab_f1"])

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel 1: Loss
    ax_loss.plot(
        df_hist["epoch"],
        df_hist["train_loss"],
        label="Train Loss (Guitarristas 00–03)",
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=4,
    )
    ax_loss.plot(
        df_hist["epoch"],
        df_hist["val_loss"],
        label="Validation Loss (Guitarrista 04)",
        color="#d62728",
        linewidth=2.2,
        marker="s",
        markersize=4,
    )
    ax_loss.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.5,
        label=f"Mejor Checkpoint (Época {best_epoch})",
    )
    ax_loss.set_title("Evolución de la Pérdida (Cross-Entropy Loss)", fontsize=11.5, fontweight="bold")
    ax_loss.set_xlabel("Época", fontsize=10)
    ax_loss.set_ylabel("Cross-Entropy Loss (121 clases)", fontsize=10)
    ax_loss.grid(True, linestyle="--", alpha=0.35)
    ax_loss.legend(loc="upper right", fontsize=9)

    # Panel 2: Accuracy & F1 Metrics
    ax_acc.plot(
        df_hist["epoch"],
        df_hist["train_acc"],
        label="Train Frame Accuracy (%)",
        color="#1f77b4",
        linewidth=2.0,
        linestyle="-",
    )
    ax_acc.plot(
        df_hist["epoch"],
        df_hist["val_acc"],
        label="Val Frame Accuracy (%)",
        color="#ff7f0e",
        linewidth=2.0,
        linestyle="-",
    )
    ax_acc.plot(
        df_hist["epoch"],
        df_hist["val_tab_f1"],
        label="Val Tablature F1-Score (%)",
        color="#2ca02c",
        linewidth=2.4,
        marker="^",
        markersize=4.5,
    )
    ax_acc.plot(
        df_hist["epoch"],
        df_hist["val_string_disamb_acc"],
        label="Val String Disambiguation Acc. (%)",
        color="#9467bd",
        linewidth=2.0,
        linestyle="-.",
    )
    ax_acc.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.5,
        label=f"Mejor Val Tab F1 = {best_tab_f1:.2f}% (Época {best_epoch})",
    )
    ax_acc.set_title(
        "Evolución de Exactitud y Métricas en Validación", fontsize=11.5, fontweight="bold"
    )
    ax_acc.set_xlabel("Época", fontsize=10)
    ax_acc.set_ylabel("Porcentaje (%)", fontsize=10)
    ax_acc.set_ylim(68.0, 101.0)
    ax_acc.grid(True, linestyle="--", alpha=0.35)
    ax_acc.legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        "Curvas de Aprendizaje de MonophonicTabCNN (Entrenamiento GPU NVIDIA RTX 4060)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_string_confusion_matrices(
    y_true: np.ndarray,
    y_pred_base: np.ndarray,
    y_pred_cnn: np.ndarray,
    output_path: Path = CONFUSION_MATRICES_PNG,
) -> Path:
    """
    Genera la figura comparativa a 300 DPI con las matrices de confusión de 6x6 por cuerda:
      - Izquierda: Baseline Heurístico (pYIN + Lowest-Fret Rule).
      - Derecha: MonophonicTabCNN (Propuesto).
    Ordenadas desde Cuerda 1 (E4) hasta Cuerda 6 (E2) para lectura musical estándar.
    """
    # Calcular sobre tramas donde ambos están activos (y también mostrar orden Cuerda 1..6)
    cm_base_counts, cm_base_norm = compute_string_confusion_matrix(
        y_true, y_pred_base, only_correct_pitch=False
    )
    cm_cnn_counts, cm_cnn_norm = compute_string_confusion_matrix(
        y_true, y_pred_cnn, only_correct_pitch=False
    )

    # Invertir el orden de los ejes (5..0) para mostrar Cuerda 1 (E4) arriba/izquierda a Cuerda 6 (E2) abajo/derecha
    order = list(reversed(range(NUM_STRINGS)))
    labels = [STRING_NAMES[i] for i in order]

    cm_base_norm = cm_base_norm[np.ix_(order, order)]
    cm_base_counts = cm_base_counts[np.ix_(order, order)]
    cm_cnn_norm = cm_cnn_norm[np.ix_(order, order)]
    cm_cnn_counts = cm_cnn_counts[np.ix_(order, order)]

    def _build_annot(norm_mat: np.ndarray, count_mat: np.ndarray) -> np.ndarray:
        annot = np.empty(norm_mat.shape, dtype=object)
        for i in range(norm_mat.shape[0]):
            for j in range(norm_mat.shape[1]):
                annot[i, j] = f"{norm_mat[i, j]:.1f}%\n({count_mat[i, j]})"
        return annot

    annot_base = _build_annot(cm_base_norm, cm_base_counts)
    annot_cnn = _build_annot(cm_cnn_norm, cm_cnn_counts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))

    sns.heatmap(
        cm_base_norm,
        annot=annot_base,
        fmt="",
        cmap="Reds",
        vmin=0.0,
        vmax=100.0,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Porcentaje por Cuerda Real (%)"},
        ax=ax1,
        annot_kws={"size": 8.5, "weight": "bold"},
    )
    ax1.set_title(
        "A) Baseline Heurístico (pYIN + Lowest-Fret Rule)\nColapso sistemático hacia Cuerda 1 (E4)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Cuerda Predicha", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cuerda Real (Ground-Truth JAMS)", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=25)
    ax1.tick_params(axis="y", rotation=0)

    sns.heatmap(
        cm_cnn_norm,
        annot=annot_cnn,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Porcentaje por Cuerda Real (%)"},
        ax=ax2,
        annot_kws={"size": 8.5, "weight": "bold"},
    )
    ax2.set_title(
        "B) MonophonicTabCNN (Propuesto — CQT 192×9)\nDiscriminación tímbrica en la diagonal principal",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Cuerda Predicha", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Cuerda Real (Ground-Truth JAMS)", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="x", rotation=25)
    ax2.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Matrices de Confusión de 6×6 por Cuerda en el Conjunto de Prueba (Guitarrista 05)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_metrics_bar_comparison(
    df_global: pd.DataFrame, output_path: Path = METRICS_BAR_PNG
) -> Path:
    """
    Genera un gráfico de barras agrupadas a 300 DPI comparando las 7 métricas clave
    entre el Baseline Heurístico y MonophonicTabCNN.
    """
    metric_cols = [
        "Pitch Precision (%)",
        "Pitch Recall (%)",
        "Pitch F1-Score (%)",
        "Tablature Precision (%)",
        "Tablature Recall (%)",
        "Tablature F1-Score (%)",
        "String Disambiguation Acc. (%)",
    ]
    short_labels = [
        "Pitch\nPrecision",
        "Pitch\nRecall",
        "Pitch\nF1-Score",
        "Tablature\nPrecision",
        "Tablature\nRecall",
        "Tablature\nF1-Score",
        "String\nDisambig. Acc.",
    ]

    base_vals = [float(df_global.loc[0, col]) for col in metric_cols]
    cnn_vals = [float(df_global.loc[1, col]) for col in metric_cols]

    x = np.arange(len(metric_cols))
    width = 0.36

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    rects1 = ax.bar(
        x - width / 2,
        base_vals,
        width,
        label="Baseline Heurístico (pYIN + Lowest-Fret Rule)",
        color="#e06666",
        edgecolor="#222222",
        linewidth=0.8,
    )
    rects2 = ax.bar(
        x + width / 2,
        cnn_vals,
        width,
        label="MonophonicTabCNN (Propuesto - CQT 192×9)",
        color="#2b7bba",
        edgecolor="#222222",
        linewidth=0.8,
    )

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#8a1c1c",
        )

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#104e8b",
        )

    ax.set_ylabel("Desempeño (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Comparación Experimental de Métricas en el Conjunto de Prueba Independiente (Guitarrista 05)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 106)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_qualitative_test_comparison(
    y_true: np.ndarray,
    y_pred_base: np.ndarray,
    y_pred_cnn: np.ndarray,
    output_path: Path = QUALITATIVE_TEST_PNG,
    max_seconds: float = 10.0,
) -> Path:
    """
    Genera una figura cualitativa a 300 DPI sobre la primera pista del guitarrista de prueba (05),
    comparando en 3 paneles sincronizados:
      1. Tablatura Real (Ground-Truth JAMS).
      2. Tablatura Predicha por MonophonicTabCNN (Propuesto).
      3. Tablatura Predicha por el Baseline Heurístico (pYIN + Lowest-Fret Rule).
    """
    test_tracks = [t for t in discover_solo_tracks() if t.split == "test"]
    sample_track = test_tracks[0]
    gt_data = np.load(sample_track.processed_path)
    frame_times = gt_data["frame_times"]
    n_track = len(frame_times)

    mask = frame_times <= max_seconds
    t_slice = frame_times[mask]

    dec_true = decode_class_array(y_true[:n_track][mask])
    dec_cnn = decode_class_array(y_pred_cnn[:n_track][mask])
    dec_base = decode_class_array(y_pred_base[:n_track][mask])

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 8.2), sharex=True)
    panels = [
        ("1. Tablatura Real (Ground-Truth JAMS)", dec_true, "#2ca02c"),
        ("2. Predicción MonophonicTabCNN (Propuesto — CQT 192×9)", dec_cnn, "#1f77b4"),
        (
            "3. Predicción Baseline Heurístico (pYIN + Lowest-Fret Rule — Sesgo a Cuerda 1)",
            dec_base,
            "#d62728",
        ),
    ]

    for ax, (title, dec, color) in zip(axes, panels):
        for s_idx in range(NUM_STRINGS):
            ax.axhline(s_idx, color="#cccccc", linestyle="-", linewidth=1.0, zorder=1)

        act = dec["active"]
        if np.any(act):
            ax.scatter(
                t_slice[act],
                dec["string_idx"][act],
                c=color,
                s=18,
                zorder=3,
            )

        # Anotar traste al inicio de cada nota
        prev_c = 0
        for idx_t in range(len(t_slice)):
            if not act[idx_t]:
                prev_c = 0
                continue
            s_val = int(dec["string_idx"][idx_t])
            f_val = int(dec["fret"][idx_t])
            c_val = (s_val * 20) + f_val + 1
            if c_val != prev_c:
                ax.text(
                    t_slice[idx_t],
                    s_val + 0.22,
                    str(f_val),
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    color="#111111",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75),
                    zorder=4,
                )
                prev_c = c_val

        ax.set_yticks(range(NUM_STRINGS))
        ax.set_yticklabels(STRING_NAMES, fontsize=8.5)
        ax.set_ylim(-0.6, NUM_STRINGS - 0.25)
        ax.set_ylabel("Cuerda", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    axes[-1].set_xlabel("Tiempo (segundos)", fontsize=10, fontweight="bold")
    axes[-1].set_xlim(0.0, float(t_slice[-1]))

    fig.suptitle(
        f"Comparación Cualitativa de Transcripción a Tablatura — Pista de Prueba: {sample_track.track_id}",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_full_evaluation() -> None:
    """Ejecuta el pipeline completo de evaluación y visualización de la Fase 5 (OE4)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Asegurar que el gráfico de muestra CQT vs Tablatura exista
    cqt_sample_path = RESULTS_DIR / "cqt_vs_tablature_sample.png"
    if not cqt_sample_path.exists():
        sample_track = discover_solo_tracks()[0]
        payload = process_single_track(sample_track, save_to_disk=True)
        plot_cqt_and_tablature_sample(sample_track, payload, output_path=cqt_sample_path)

    y_true, y_pred_base, y_pred_cnn, df_base_tracks, df_cnn_tracks = (
        load_or_compute_test_predictions()
    )

    tables = build_comparison_tables(
        y_true, y_pred_base, y_pred_cnn, df_base_tracks, df_cnn_tracks
    )

    p_curves = plot_learning_curves()
    p_cm = plot_string_confusion_matrices(y_true, y_pred_base, y_pred_cnn)
    p_bars = plot_metrics_bar_comparison(tables["df_global"])
    p_qual = plot_qualitative_test_comparison(y_true, y_pred_base, y_pred_cnn)

    stats_info = tables["stats_summary"]

    print("\n" + "=" * 84)
    print("FASE 5 (OE4) — EVALUACIÓN COMPARATIVA FINAL Y EXPORTACIÓN DE GRÁFICOS (300 DPI)")
    print("=" * 84)
    print("\n1. TABLA COMPARATIVA GLOBAL (TEST SET: GUITARRISTA 05):")
    print(tables["df_global"].to_string(index=False))

    print("\n2. DESEMPEÑO DE DESAMBIGUACIÓN POR CUERDA:")
    print(tables["df_per_string"].to_string(index=False))

    print("\n3. DESEMPEÑO POR ESTILO MUSICAL:")
    print(tables["df_per_style"].to_string(index=False))

    print("\n4. PRUEBAS DE SIGNIFICANCIA ESTADÍSTICA PAREADAS (N = 30 pistas de prueba):")
    print(
        f"   - Tablature F1   : t = {stats_info['t_stat_tab']:.4f} "
        f"(p = {stats_info['p_val_t_tab']:.4e}) | "
        f"Wilcoxon W = {stats_info['w_stat_tab']:.1f} (p = {stats_info['p_val_w_tab']:.4e})"
    )
    print(
        f"   - String Disamb. : t = {stats_info['t_stat_str']:.4f} "
        f"(p = {stats_info['p_val_t_str']:.4e}) | "
        f"Wilcoxon W = {stats_info['w_stat_str']:.1f} (p = {stats_info['p_val_w_str']:.4e})"
    )

    print("\n5. ARCHIVOS EXPORTADOS EN `results/` PARA LA TESIS:")
    print(f"   - Tabla CSV global         : {METRICS_COMPARISON_CSV}")
    print(f"   - Reporte Markdown completo: {METRICS_COMPARISON_MD}")
    print(f"   - Tabla CSV por cuerda     : {PER_STRING_CSV}")
    print(f"   - Tabla CSV por estilo     : {PER_STYLE_CSV}")
    print(f"   - Figura 1 (300 DPI)       : {cqt_sample_path}")
    print(f"   - Figura 2 (300 DPI)       : {p_curves}")
    print(f"   - Figura 3 (300 DPI)       : {p_cm}")
    print(f"   - Figura 4 (300 DPI)       : {p_bars}")
    print(f"   - Figura 5 (300 DPI)       : {p_qual}")
    print("=" * 84)


if __name__ == "__main__":
    run_full_evaluation()
