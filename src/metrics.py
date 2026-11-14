"""
Funciones de evaluación científica compartidas entre el Baseline Heurístico (OE3)
y la Red Neuronal Convolucional TabCNN Monofónica (OE2).

Calcula a nivel de trama temporal (frame-level):
1. Pitch Precision, Recall y F1-Score (acierto en nota MIDI sin importar la cuerda).
2. Tablature Precision, Recall y F1-Score (acierto exacto y simultáneo en cuerda y traste).
3. String Disambiguation Accuracy (porcentaje de acierto en la elección de cuerda 1..6
   en las tramas donde la nota musical fue detectada correctamente).
4. Matrices de confusión de 6x6 por cuerda (en conteos absolutos y normalizada por fila).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix

from src.config import NUM_FRETS, NUM_STRINGS, OPEN_STRING_MIDI


OPEN_STRING_MIDI_ARRAY = np.asarray(OPEN_STRING_MIDI, dtype=np.int16)


def decode_class_array(class_ids: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Decodifica vectorizadamente un arreglo 1D de clases en [0, 120] hacia:
      - active        : bool (True si class_id > 0)
      - string_idx    : int8 en [-1, 0..5] (0 = 6.ª cuerda E2 .. 5 = 1.ª cuerda E4)
      - string_number : int8 en [0, 1..6] (1 = 1.ª cuerda E4 .. 6 = 6.ª cuerda E2)
      - fret          : int8 en [-1, 0..19]
      - midi_note     : int16 en [0, 40..83]
    """
    class_ids = np.asarray(class_ids, dtype=np.int64)
    active = class_ids > 0

    string_idx = np.full(class_ids.shape, -1, dtype=np.int8)
    string_number = np.zeros(class_ids.shape, dtype=np.int8)
    fret = np.full(class_ids.shape, -1, dtype=np.int8)
    midi_note = np.zeros(class_ids.shape, dtype=np.int16)

    if np.any(active):
        zero_based = class_ids[active] - 1
        s_idx = (zero_based // NUM_FRETS).astype(np.int8)
        f_val = (zero_based % NUM_FRETS).astype(np.int8)

        string_idx[active] = s_idx
        string_number[active] = (NUM_STRINGS - s_idx).astype(np.int8)
        fret[active] = f_val
        midi_note[active] = OPEN_STRING_MIDI_ARRAY[s_idx] + f_val

    return {
        "active": active,
        "string_idx": string_idx,
        "string_number": string_number,
        "fret": fret,
        "midi_note": midi_note,
    }


def _safe_prf1(tp: int, pred_pos: int, true_pos: int) -> Tuple[float, float, float]:
    """Calcula Precision, Recall y F1-Score evitando divisiones por cero."""
    precision = float(tp / pred_pos) if pred_pos > 0 else 0.0
    recall = float(tp / true_pos) if true_pos > 0 else 0.0
    if (precision + recall) > 0.0:
        f1 = float(2.0 * precision * recall / (precision + recall))
    else:
        f1 = 0.0
    return precision, recall, f1


def compute_amt_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evalúa un vector de predicciones `y_pred` frente al ground-truth `y_true`
    (ambos codificados en el espacio de 121 clases [0..120]).

    Retorna diccionario con todas las métricas principales y conteos de soporte.
    """
    true_dec = decode_class_array(y_true)
    pred_dec = decode_class_array(y_pred)

    true_active = true_dec["active"]
    pred_active = pred_dec["active"]
    both_active = true_active & pred_active

    n_total_frames = int(len(y_true))
    n_true_active = int(np.sum(true_active))
    n_pred_active = int(np.sum(pred_active))

    # 1. Métricas de Pitch (acierto en la nota MIDI sin importar la cuerda)
    pitch_correct_mask = both_active & (true_dec["midi_note"] == pred_dec["midi_note"])
    tp_pitch = int(np.sum(pitch_correct_mask))
    pitch_precision, pitch_recall, pitch_f1 = _safe_prf1(
        tp=tp_pitch, pred_pos=n_pred_active, true_pos=n_true_active
    )

    # 2. Métricas de Tablatura (acierto simultáneo en instante, cuerda y traste)
    tab_correct_mask = both_active & (y_true == y_pred)
    tp_tab = int(np.sum(tab_correct_mask))
    tab_precision, tab_recall, tab_f1 = _safe_prf1(
        tp=tp_tab, pred_pos=n_pred_active, true_pos=n_true_active
    )

    # 3. String Disambiguation Accuracy:
    # Porcentaje de acierto en la elección de la cuerda (1 a 6) evaluado sobre las
    # tramas donde la nota musical (Pitch MIDI) fue detectada correctamente.
    if tp_pitch > 0:
        string_correct_given_pitch = int(
            np.sum(
                true_dec["string_idx"][pitch_correct_mask]
                == pred_dec["string_idx"][pitch_correct_mask]
            )
        )
        string_disambiguation_acc = float(string_correct_given_pitch / tp_pitch)
    else:
        string_disambiguation_acc = 0.0

    # 4. Exactitud global en las 121 clases (incluyendo silencios)
    overall_frame_acc = float(np.mean(y_true == y_pred)) if n_total_frames > 0 else 0.0

    # 5. Exactitud de detección de actividad (Voicing Accuracy)
    voicing_acc = float(np.mean(true_active == pred_active)) if n_total_frames > 0 else 0.0

    return {
        "pitch_precision": pitch_precision,
        "pitch_recall": pitch_recall,
        "pitch_f1": pitch_f1,
        "tab_precision": tab_precision,
        "tab_recall": tab_recall,
        "tab_f1": tab_f1,
        "string_disambiguation_accuracy": string_disambiguation_acc,
        "overall_frame_accuracy": overall_frame_acc,
        "voicing_accuracy": voicing_acc,
        "total_frames": float(n_total_frames),
        "true_active_frames": float(n_true_active),
        "pred_active_frames": float(n_pred_active),
        "tp_pitch": float(tp_pitch),
        "tp_tab": float(tp_tab),
    }


def compute_string_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    only_correct_pitch: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye la matriz de confusión de 6x6 por cuerda sobre las tramas donde
    tanto la anotación real como la predicción están activas (o solo donde el
    pitch MIDI fue acertado si `only_correct_pitch=True`).

    El orden de los índices es string_idx in [0, 1, 2, 3, 4, 5]:
      - 0: Cuerda 6 (E2)
      - 1: Cuerda 5 (A2)
      - 2: Cuerda 4 (D3)
      - 3: Cuerda 3 (G3)
      - 4: Cuerda 2 (B3)
      - 5: Cuerda 1 (E4)

    Retorna:
        cm_counts : Matriz (6, 6) en enteros.
        cm_norm   : Matriz (6, 6) normalizada por fila (porcentaje en [0, 100]).
    """
    true_dec = decode_class_array(y_true)
    pred_dec = decode_class_array(y_pred)

    if only_correct_pitch:
        mask = (
            true_dec["active"]
            & pred_dec["active"]
            & (true_dec["midi_note"] == pred_dec["midi_note"])
        )
    else:
        mask = true_dec["active"] & pred_dec["active"]

    true_strings = true_dec["string_idx"][mask]
    pred_strings = pred_dec["string_idx"][mask]

    cm_counts = confusion_matrix(
        true_strings, pred_strings, labels=list(range(NUM_STRINGS))
    )
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_counts.astype(np.float64) * 100.0,
        row_sums,
        out=np.zeros_like(cm_counts, dtype=np.float64),
        where=row_sums > 0,
    )
    return cm_counts, cm_norm
