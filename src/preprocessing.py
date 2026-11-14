"""
Módulo 1 (OE1): Ingesta, Exploración de Datos, Preprocesamiento CQT y Alineación JAMS.

Funciones principales:
1. Descubrimiento y filtrado estricto de pistas monofónicas (*_solo) con partición Player-Split.
2. Submuestreo de audio a 22050 Hz, normalización de amplitud y cálculo de CQT
   (192 bins = 8 octavas x 24 bins/octava desde C1, hop_length = 512).
3. Extracción de etiquetas desde archivos .jams por cada una de las 6 cuerdas,
   resolviendo traslapes mediante prioridad de ataque más reciente (onset) y energía CQT.
4. Construcción de ventanas contextuales deslizantes de 9 tramas (192 x 9).
5. Generación de figura de verificación (Espectrograma CQT alineado con su tablatura real a 300 DPI).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    ANNOTATION_DIR,
    AUDIO_DIR,
    BINS_PER_OCTAVE,
    CONTEXT_WINDOW,
    FIGURE_DPI,
    FMIN_NOTE,
    HALF_CONTEXT,
    HOP_LENGTH,
    MAX_FRET,
    N_BINS,
    NUM_CLASSES,
    NUM_FRETS,
    NUM_STRINGS,
    OPEN_STRING_MIDI,
    PROCESSED_DIR,
    RESULTS_DIR,
    SAMPLE_RATE,
    SILENCE_CLASS_ID,
    STRING_NAMES,
    TEST_PLAYERS,
    TRACK_MODE_FILTER,
    TRAIN_PLAYERS,
    VAL_PLAYERS,
    decode_tab_class,
    encode_tab_class,
    ensure_project_directories,
)


# =============================================================================
# 1. ESTRUCTURAS DE DATOS Y EXPLORADOR DEL DATASET
# =============================================================================
@dataclass(frozen=True)
class TrackMetadata:
    """Metadatos de una pista monofónica (_solo) de GuitarSet."""
    track_id: str
    player_id: str
    style_and_tempo: str
    split: str               # "train", "val" o "test"
    wav_path: Path
    jams_path: Path
    processed_path: Path


@dataclass
class NoteEvent:
    """Representa una nota individual extraída de note_midi en un archivo .jams."""
    string_idx: int          # 0 (6.ª cuerda, E2=40) .. 5 (1.ª cuerda, E4=64)
    onset: float             # Tiempo de inicio en segundos
    offset: float            # Tiempo de término en segundos
    midi_float: float        # Valor MIDI continuo original en JAMS
    midi_note: int           # Nota MIDI entera redondeada
    fret: int                # Traste físico ejecutado in [0, 19]


def assign_player_split(player_id: str) -> str:
    """Asigna la partición ('train', 'val', 'test') según el identificador del guitarrista."""
    if player_id in TRAIN_PLAYERS:
        return "train"
    if player_id in VAL_PLAYERS:
        return "val"
    if player_id in TEST_PLAYERS:
        return "test"
    raise ValueError(f"Guitarrista desconocido fuera de GuitarSet (00-05): {player_id}")


def discover_solo_tracks() -> List[TrackMetadata]:
    """
    Escanea data/raw/annotation y data/raw/audio_mono-mic filtrando EXCLUSIVAMENTE
    las pistas monofónicas (*_solo) y descartando cualquier pista *_comp.
    """
    ensure_project_directories()

    jams_files = sorted(ANNOTATION_DIR.glob(f"*{TRACK_MODE_FILTER}.jams"))
    tracks: List[TrackMetadata] = []

    for jams_path in jams_files:
        track_id = jams_path.stem  # ej. "00_BN1-129-Eb_solo"
        if "_comp" in track_id or not track_id.endswith(TRACK_MODE_FILTER):
            continue

        wav_path = AUDIO_DIR / f"{track_id}_mic.wav"
        if not wav_path.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo de audio correspondiente para {jams_path.name}: {wav_path}"
            )

        parts = track_id.split("_")
        player_id = parts[0]
        style_and_tempo = parts[1] if len(parts) > 1 else "unknown"
        split = assign_player_split(player_id)
        processed_path = PROCESSED_DIR / split / f"{track_id}.npz"

        tracks.append(
            TrackMetadata(
                track_id=track_id,
                player_id=player_id,
                style_and_tempo=style_and_tempo,
                split=split,
                wav_path=wav_path,
                jams_path=jams_path,
                processed_path=processed_path,
            )
        )

    return tracks


# =============================================================================
# 2. EXTRACCIÓN DE CQT Y VENTANAS CONTEXTUALES
# =============================================================================
def load_and_normalize_audio(wav_path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Carga un archivo .wav en mono a 22050 Hz y normaliza su amplitud pico a [-1, 1].
    """
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    peak = np.max(np.abs(y))
    if peak > 1e-8:
        y = y / peak
    return y.astype(np.float32)


def compute_cqt_spectrogram(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    fmin_note: str = FMIN_NOTE,
    n_bins: int = N_BINS,
    bins_per_octave: int = BINS_PER_OCTAVE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula la Transformada de Q Constante (CQT) de la señal normalizada.

    Retorna:
        cqt_norm : np.ndarray de forma (192, T) en float32 normalizado en [0, 1].
        cqt_db   : np.ndarray de forma (192, T) en float32 en escala dB [-80, 0].
    """
    fmin_hz = float(librosa.note_to_hz(fmin_note))
    cqt_complex = librosa.cqt(
        y=y,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin_hz,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
    )
    cqt_mag = np.abs(cqt_complex)
    cqt_db = librosa.amplitude_to_db(cqt_mag, ref=np.max).astype(np.float32)
    # Normalización lineal de [-80 dB, 0 dB] -> [0.0, 1.0]
    cqt_norm = np.clip((cqt_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    return cqt_norm, cqt_db


def pad_cqt_for_context(cqt_matrix: np.ndarray, half_context: int = HALF_CONTEXT) -> np.ndarray:
    """
    Aplica zero-padding temporal a izquierda y derecha para extraer ventanas de 9 tramas.
    Entrada: (192, T) -> Salida: (192, T + 2 * half_context).
    """
    return np.pad(
        cqt_matrix,
        pad_width=((0, 0), (half_context, half_context)),
        mode="constant",
        constant_values=0.0,
    )


def extract_context_window(
    padded_cqt: np.ndarray, frame_idx: int, context_window: int = CONTEXT_WINDOW
) -> np.ndarray:
    """
    Extrae la ventana contextual centrada en `frame_idx` a partir de un CQT con padding.
    Retorna un tensor de dimensión (192, 9).
    """
    return padded_cqt[:, frame_idx : frame_idx + context_window]


def build_all_context_windows(
    cqt_matrix: np.ndarray, context_window: int = CONTEXT_WINDOW
) -> np.ndarray:
    """
    Construye un arreglo con todas las ventanas deslizantes de una pista usando vistas
    eficientes en memoria (sliding_window_view).
    Entrada: (192, T) -> Salida: (T, 192, 9).
    """
    half = context_window // 2
    padded = pad_cqt_for_context(cqt_matrix, half_context=half)
    # sliding_window_view sobre el eje temporal (axis=1) produce (192, T, 9)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window_shape=context_window, axis=1
    )
    # Transponer a (T, 192, 9)
    return np.transpose(windows, (1, 0, 2))


# =============================================================================
# 3. EXTRACCIÓN Y ALINEACIÓN DE ETIQUETAS JAMS POR CUERDA Y TRASTE
# =============================================================================
def parse_jams_note_events(jams_path: Path) -> Tuple[List[NoteEvent], int]:
    """
    Lee un archivo .jams de GuitarSet y extrae todas las notas de las 6 cuerdas
    desde los bloques `namespace == "note_midi"`.

    Retorna:
        events: Lista de NoteEvent válida en el diapasón (cuerdas 0..5, trastes 0..19).
        out_of_range_count: Cantidad de notas descartadas/ajustadas fuera de [0, 19].
    """
    with open(jams_path, "r", encoding="utf-8") as f:
        jams_data = json.load(f)

    events: List[NoteEvent] = []
    out_of_range_count = 0

    for ann in jams_data.get("annotations", []):
        if ann.get("namespace") != "note_midi":
            continue

        data_source = str(ann.get("annotation_metadata", {}).get("data_source", "")).strip()
        if data_source not in {"0", "1", "2", "3", "4", "5"}:
            continue

        string_idx = int(data_source)
        open_midi = OPEN_STRING_MIDI[string_idx]

        for obs in ann.get("data", []):
            onset = float(obs["time"])
            duration = float(obs["duration"])
            offset = onset + duration
            midi_float = float(obs["value"])
            midi_note = int( np.rint(midi_float) )
            fret = midi_note - open_midi

            if fret < 0 or fret > MAX_FRET:
                out_of_range_count += 1
                fret = int(np.clip(fret, 0, MAX_FRET))
                midi_note = open_midi + fret

            events.append(
                NoteEvent(
                    string_idx=string_idx,
                    onset=onset,
                    offset=offset,
                    midi_float=midi_float,
                    midi_note=midi_note,
                    fret=fret,
                )
            )

    # Ordenar cronológicamente por tiempo de inicio (onset)
    events.sort(key=lambda e: (e.onset, e.string_idx))
    return events, out_of_range_count


def midi_to_cqt_bin(midi_note: int, fmin_note: str = FMIN_NOTE, bins_per_octave: int = BINS_PER_OCTAVE) -> int:
    """Calcula el índice de bin CQT más cercano a una nota MIDI dada."""
    fmin_midi = int(round(librosa.note_to_midi(fmin_note)))
    semitones_from_fmin = midi_note - fmin_midi
    bins_per_semitone = bins_per_octave // 12
    bin_idx = semitones_from_fmin * bins_per_semitone
    return int(np.clip(bin_idx, 0, N_BINS - 1))


def align_jams_to_cqt_frames(
    events: List[NoteEvent],
    cqt_norm: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
) -> Dict[str, np.ndarray]:
    """
    Alinea los eventos de nota extraídos del JAMS con las T tramas temporales del CQT.

    Regla de desambiguación en traslapes de pistas `_solo`:
    Si más de una cuerda figura activa en la trama `t`, se selecciona la nota cuyo
    ataque (`onset`) sea más reciente (con tolerancia de 5 ms). Si dos notas tienen
    un ataque prácticamente simultáneo (diferencia <= 5 ms), se selecciona aquella
    con mayor energía en el bin de su frecuencia fundamental dentro del CQT.

    Retorna diccionario con arreglos de longitud T:
        - class_id      : int64 en [0, 120] (0 = silencio)
        - string_idx    : int8 en [-1, 0..5] (-1 = silencio, 0 = 6.ª cuerda .. 5 = 1.ª cuerda)
        - string_number : int8 en [0, 1..6] (0 = silencio, 1 = 1.ª cuerda .. 6 = 6.ª cuerda)
        - fret          : int8 en [-1, 0..19] (-1 = silencio)
        - midi_note     : int16 en [0, 40..83] (0 = silencio)
        - overlap_mask  : bool indicando si hubo traslape entre >=2 notas en esa trama
    """
    num_frames = cqt_norm.shape[1]
    frame_times = librosa.frames_to_time(
        np.arange(num_frames), sr=sr, hop_length=hop_length
    )

    class_ids = np.full(num_frames, SILENCE_CLASS_ID, dtype=np.int64)
    string_indices = np.full(num_frames, -1, dtype=np.int8)
    string_numbers = np.zeros(num_frames, dtype=np.int8)
    frets = np.full(num_frames, -1, dtype=np.int8)
    midi_notes = np.zeros(num_frames, dtype=np.int16)
    overlap_mask = np.zeros(num_frames, dtype=bool)

    # Para cada trama, coleccionar candidatos activos
    candidates_per_frame: List[List[NoteEvent]] = [[] for _ in range(num_frames)]

    for ev in events:
        start_frame = int(np.searchsorted(frame_times, ev.onset, side="left"))
        end_frame = int(np.searchsorted(frame_times, ev.offset, side="right"))
        start_frame = max(0, start_frame)
        end_frame = min(num_frames, end_frame)
        for frame_idx in range(start_frame, end_frame):
            candidates_per_frame[frame_idx].append(ev)

    for frame_idx, candidates in enumerate(candidates_per_frame):
        if not candidates:
            continue

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            overlap_mask[frame_idx] = True
            # Priorizar el ataque (onset) más reciente; si hay empate (<= 5 ms), usar energía CQT en f0
            max_onset = max(c.onset for c in candidates)
            recent_candidates = [c for c in candidates if (max_onset - c.onset) <= 0.005]
            if len(recent_candidates) == 1:
                chosen = recent_candidates[0]
            else:
                chosen = max(
                    recent_candidates,
                    key=lambda c: float(cqt_norm[midi_to_cqt_bin(c.midi_note), frame_idx]),
                )

        c_id = encode_tab_class(chosen.string_idx, chosen.fret)
        class_ids[frame_idx] = c_id
        string_indices[frame_idx] = chosen.string_idx
        string_numbers[frame_idx] = NUM_STRINGS - chosen.string_idx
        frets[frame_idx] = chosen.fret
        midi_notes[frame_idx] = chosen.midi_note

    return {
        "class_id": class_ids,
        "string_idx": string_indices,
        "string_number": string_numbers,
        "fret": frets,
        "midi_note": midi_notes,
        "overlap_mask": overlap_mask,
        "frame_times": frame_times.astype(np.float32),
    }


# =============================================================================
# 4. PIPELINE DE PROCESAMIENTO DE UNA PISTA Y DEL DATASET COMPLETO
# =============================================================================
def process_single_track(track: TrackMetadata, save_to_disk: bool = True) -> Dict[str, np.ndarray]:
    """
    Procesa íntegramente una pista monofónica (.wav + .jams):
    1. Carga y normaliza audio a 22050 Hz.
    2. Calcula CQT de 192 bins (hop_length = 512).
    3. Extrae y alinea etiquetas de cuerda y traste trama a trama.
    4. Guarda el archivo comprimido `.npz` en `data/processed/<split>/<track_id>.npz`.
    """
    y = load_and_normalize_audio(track.wav_path, sr=SAMPLE_RATE)
    cqt_norm, cqt_db = compute_cqt_spectrogram(y, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    events, _ = parse_jams_note_events(track.jams_path)
    aligned = align_jams_to_cqt_frames(events, cqt_norm, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)

    payload = {
        "cqt_norm": cqt_norm,                      # (192, T) float32 en [0, 1]
        "cqt_db": cqt_db,                          # (192, T) float32 en [-80, 0] dB
        "class_id": aligned["class_id"],           # (T,) int64 en [0, 120]
        "string_idx": aligned["string_idx"],       # (T,) int8 en [-1, 0..5]
        "string_number": aligned["string_number"], # (T,) int8 en [0, 1..6]
        "fret": aligned["fret"],                   # (T,) int8 en [-1, 0..19]
        "midi_note": aligned["midi_note"],         # (T,) int16 en [0, 40..83]
        "overlap_mask": aligned["overlap_mask"],   # (T,) bool
        "frame_times": aligned["frame_times"],     # (T,) float32
    }

    if save_to_disk:
        track.processed_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            track.processed_path,
            cqt_norm=payload["cqt_norm"],
            class_id=payload["class_id"],
            string_idx=payload["string_idx"],
            string_number=payload["string_number"],
            fret=payload["fret"],
            midi_note=payload["midi_note"],
            overlap_mask=payload["overlap_mask"],
            frame_times=payload["frame_times"],
        )

    return payload


def plot_cqt_and_tablature_sample(
    track: TrackMetadata,
    payload: Dict[str, np.ndarray],
    output_path: Optional[Path] = None,
    max_seconds: float = 10.0,
) -> Path:
    """
    Genera la figura científica a 300 DPI que muestra:
      - Panel superior: Espectrograma CQT (192 bins, 8 octavas) en dB.
      - Panel inferior: Tablatura física real alineada trama a trama (Cuerdas 1 a 6 y número de traste).
    """
    if output_path is None:
        output_path = RESULTS_DIR / "cqt_vs_tablature_sample.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_times = payload["frame_times"]
    mask_time = frame_times <= max_seconds
    cqt_db_slice = payload["cqt_db"][:, mask_time]
    times_slice = frame_times[mask_time]
    string_idx_slice = payload["string_idx"][mask_time]
    fret_slice = payload["fret"][mask_time]

    fig, (ax_cqt, ax_tab) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    # 1. Espectrograma CQT
    fmin_hz = float(librosa.note_to_hz(FMIN_NOTE))
    img = librosa.display.specshow(
        cqt_db_slice,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        fmin=fmin_hz,
        bins_per_octave=BINS_PER_OCTAVE,
        x_axis="time",
        y_axis="cqt_note",
        cmap="magma",
        ax=ax_cqt,
    )
    ax_cqt.set_title(
        f"Espectrograma CQT (192 bins, 24 bins/octava) — Pista: {track.track_id}",
        fontsize=12,
        fontweight="bold",
    )
    ax_cqt.set_xlabel("")
    ax_cqt.set_ylabel("Frecuencia / Nota Musical", fontsize=10)
    cbar = fig.colorbar(img, ax=ax_cqt, format="%+2.0f dB", pad=0.015)
    cbar.set_label("Magnitud (dB)", fontsize=9)

    # 2. Tablatura alineada trama a trama
    # Dibujar las 6 líneas horizontales de la tablatura (arriba Cuerda 1 E4, abajo Cuerda 6 E2)
    for s_idx in range(NUM_STRINGS):
        ax_tab.axhline(s_idx, color="#cccccc", linestyle="-", linewidth=1.1, zorder=1)

    active_mask = string_idx_slice >= 0
    scatter_Colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for s_idx in range(NUM_STRINGS):
        s_mask = string_idx_slice == s_idx
        if np.any(s_mask):
            ax_tab.scatter(
                times_slice[s_mask],
                string_idx_slice[s_mask],
                c=scatter_Colors[s_idx],
                s=22,
                label=STRING_NAMES[s_idx],
                zorder=3,
            )

    # Anotar el número de traste al inicio de cada segmento contiguo de nota
    prev_class = SILENCE_CLASS_ID
    for t_idx in range(len(times_slice)):
        if not active_mask[t_idx]:
            prev_class = SILENCE_CLASS_ID
            continue
        cur_s = int(string_idx_slice[t_idx])
        cur_f = int(fret_slice[t_idx])
        cur_class = encode_tab_class(cur_s, cur_f)
        if cur_class != prev_class:
            ax_tab.text(
                times_slice[t_idx],
                cur_s + 0.23,
                str(cur_f),
                fontsize=7.5,
                fontweight="bold",
                ha="center",
                va="bottom",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
                zorder=4,
            )
            prev_class = cur_class

    ax_tab.set_yticks(range(NUM_STRINGS))
    ax_tab.set_yticklabels(STRING_NAMES, fontsize=9)
    ax_tab.set_ylim(-0.6, NUM_STRINGS - 0.3)
    ax_tab.set_xlim(0.0, float(times_slice[-1]) if len(times_slice) > 0 else max_seconds)
    ax_tab.set_xlabel("Tiempo (segundos)", fontsize=10)
    ax_tab.set_ylabel("Cuerda de la Guitarra", fontsize=10)
    ax_tab.set_title(
        "Tablatura Real Alineada Trama a Trama (Anotación JAMS: Cuerda Activa y N.° de Traste)",
        fontsize=11,
        fontweight="bold",
    )
    ax_tab.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()

    # Ajustar ancho del panel inferior para alinear exactamente el eje X con el CQT
    pos_cqt = ax_cqt.get_position()
    pos_tab = ax_tab.get_position()
    ax_tab.set_position([pos_cqt.x0, pos_tab.y0, pos_cqt.width, pos_tab.height])

    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_sample_verification(sample_index: int = 0) -> None:
    """
    Ejecuta la prueba de Fase 2 sobre una pista monofónica de muestra, verificando:
    - Exploración de las 180 pistas *_solo.
    - Extracción CQT (192 bins) y construcción de ventanas contextuales (192 x 9).
    - Alineación trama a trama con JAMS y decodificación de clases.
    - Generación del gráfico results/cqt_vs_tablature_sample.png a 300 DPI.
    """
    tracks = discover_solo_tracks()
    sample_track = tracks[sample_index]

    print("=" * 75)
    print("FASE 2 — PRUEBA DE EXPLORACIÓN, CQT (192x9) Y ALINEACIÓN JAMS")
    print("=" * 75)
    print(f"Total pistas monofónicas (*_solo) descubiertas : {len(tracks)}")
    print(f"Pista seleccionada para prueba                 : {sample_track.track_id}")
    print(f"Guitarrista / Partición                        : {sample_track.player_id} ({sample_track.split})")
    print(f"Archivo de audio                               : {sample_track.wav_path.name}")
    print(f"Archivo JAMS                                   : {sample_track.jams_path.name}")

    payload = process_single_track(sample_track, save_to_disk=True)
    windows = build_all_context_windows(payload["cqt_norm"], context_window=CONTEXT_WINDOW)

    total_frames = len(payload["class_id"])
    active_frames = int(np.sum(payload["class_id"] > 0))
    silence_frames = total_frames - active_frames
    overlap_frames = int(np.sum(payload["overlap_mask"]))

    print("-" * 75)
    print(f"Dimensión matriz CQT (N_BINS, T)               : {payload['cqt_norm'].shape}")
    print(f"Dimensión tensor ventanas contextuales (T,192,9): {windows.shape}")
    print(f"Forma de entrada individual para la CNN        : (1, {windows.shape[1]}, {windows.shape[2]})")
    print(f"Total de tramas temporales (~23.22 ms/trama)   : {total_frames}")
    print(f"Tramas con nota activa                         : {active_frames} ({100.0 * active_frames / total_frames:.1f}%)")
    print(f"Tramas en silencio (clase 0)                   : {silence_frames} ({100.0 * silence_frames / total_frames:.1f}%)")
    print(f"Tramas con traslape resuelto (último ataque)   : {overlap_frames} ({100.0 * overlap_frames / total_frames:.1f}%)")
    print("-" * 75)
    print("Distribución de tramas activas por cuerda en la pista de prueba:")
    for s_idx in range(NUM_STRINGS):
        count_s = int(np.sum(payload["string_idx"] == s_idx))
        pct_s = (100.0 * count_s / active_frames) if active_frames > 0 else 0.0
        print(f"  - {STRING_NAMES[s_idx]} (idx={s_idx}) : {count_s:4d} tramas ({pct_s:5.1f}%)")

    fig_path = plot_cqt_and_tablature_sample(sample_track, payload)
    print("-" * 75)
    print(f"Tensor procesado guardado en : {sample_track.processed_path}")
    print(f"Gráfico 300 DPI generado en  : {fig_path}")
    print("=" * 75)


def preprocess_all_tracks(force: bool = False) -> pd.DataFrame:
    """
    Procesa las 180 pistas monofónicas (*_solo) de GuitarSet y guarda sus tensores
    CQT y etiquetas alineadas en `data/processed/<split>/<track_id>.npz`.
    Además exporta un resumen estadístico del dataset en `results/dataset_summary.csv`.
    """
    tracks = discover_solo_tracks()
    records: List[Dict[str, object]] = []

    print(f"Procesando las {len(tracks)} pistas monofónicas de GuitarSet...")
    for track in tqdm(tracks, desc="Extrayendo CQT + JAMS"):
        if track.processed_path.exists() and not force:
            data = np.load(track.processed_path)
            class_id = data["class_id"]
            string_idx = data["string_idx"]
            overlap_mask = data["overlap_mask"]
        else:
            payload = process_single_track(track, save_to_disk=True)
            class_id = payload["class_id"]
            string_idx = payload["string_idx"]
            overlap_mask = payload["overlap_mask"]

        n_frames = int(len(class_id))
        n_active = int(np.sum(class_id > 0))
        records.append(
            {
                "track_id": track.track_id,
                "player_id": track.player_id,
                "split": track.split,
                "num_frames": n_frames,
                "duration_sec": round(n_frames * HOP_LENGTH / SAMPLE_RATE, 2),
                "active_frames": n_active,
                "silence_frames": n_frames - n_active,
                "overlap_frames": int(np.sum(overlap_mask)),
                **{
                    f"string_{6 - s_idx}_frames": int(np.sum(string_idx == s_idx))
                    for s_idx in range(NUM_STRINGS)
                },
            }
        )

    df = pd.DataFrame(records)
    summary_csv = RESULTS_DIR / "dataset_summary.csv"
    df.to_csv(summary_csv, index=False)
    print(f"\nResumen del dataset exportado en: {summary_csv}")
    print(
        df.groupby("split")[["num_frames", "active_frames", "silence_frames", "overlap_frames"]]
        .sum()
        .to_string()
    )
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Módulo 1 (OE1): Preprocesamiento CQT y Alineación JAMS en GuitarSet."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Ejecuta la prueba sobre una pista monofónica y genera el gráfico CQT vs Tablatura.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Procesa las 180 pistas _solo y guarda los tensores .npz en data/processed/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula los archivos .npz aunque ya existan en disco.",
    )
    args = parser.parse_args()

    if args.all:
        preprocess_all_tracks(force=args.force)
    else:
        run_sample_verification()
