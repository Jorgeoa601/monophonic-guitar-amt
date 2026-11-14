"""
Configuración centralizada del proyecto Monophonic Guitar AMT (CINF200).

Define todas las rutas relativas (basadas en Path(__file__)), constantes físicas y
musicales de la guitarra acústica en afinación estándar, parámetros de la Transformada
de Q Constante (CQT), partición sin Data Leakage (Player-Split) e hiperparámetros
de entrenamiento para la CNN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1. ESTRUCTURA DE DIRECTORIOS (RUTAS RELATIVAS MEDIANTE Path(__file__))
# =============================================================================
SRC_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SRC_DIR.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
ANNOTATION_DIR: Path = RAW_DIR / "annotation"
AUDIO_DIR: Path = RAW_DIR / "audio_mono-mic"
PROCESSED_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"


# =============================================================================
# 2. PARTICIÓN DEL DATASET GUITARSET (PLAYER-SPLIT SIN DATA LEAKAGE)
# =============================================================================
# GuitarSet cuenta con 6 intérpretes: 00, 01, 02, 03, 04, 05.
# Se utilizan EXCLUSIVAMENTE las pistas monofónicas (*_solo).
TRACK_MODE_FILTER: str = "_solo"

ALL_PLAYERS: Tuple[str, ...] = ("00", "01", "02", "03", "04", "05")
DEV_PLAYERS: Tuple[str, ...] = ("00", "01", "02", "03", "04")  # Desarrollo (Train + Val)
TRAIN_PLAYERS: Tuple[str, ...] = ("00", "01", "02", "03")      # 120 pistas _solo (80% Dev)
VAL_PLAYERS: Tuple[str, ...] = ("04",)                         # 30 pistas _solo (20% Dev, Player-Independent)
TEST_PLAYERS: Tuple[str, ...] = ("05",)                        # 30 pistas _solo (Evaluación Final Ciega)


# =============================================================================
# 3. PARÁMETROS DE PROCESAMIENTO DE SEÑAL Y CQT (MÓDULO 1 - OE1)
# =============================================================================
SAMPLE_RATE: int = 22050
HOP_LENGTH: int = 512                  # ~23.22 ms por trama a 22050 Hz
FRAME_DURATION_SEC: float = HOP_LENGTH / SAMPLE_RATE

FMIN_NOTE: str = "C1"                  # ~32.70 Hz
BINS_PER_OCTAVE: int = 24              # 2 bins por semitono
N_OCTAVES: int = 8
N_BINS: int = BINS_PER_OCTAVE * N_OCTAVES  # 192 bins frecuenciales

CONTEXT_WINDOW: int = 9                # Ventana deslizante de 9 tramas centrada en t
HALF_CONTEXT: int = CONTEXT_WINDOW // 2    # 4 tramas a izquierda y 4 a derecha
INPUT_SHAPE: Tuple[int, int, int] = (1, N_BINS, CONTEXT_WINDOW)  # (C, H, W) = (1, 192, 9)


# =============================================================================
# 4. PARÁMETROS FÍSICOS DE LA GUITARRA Y ESPACIO DE CLASES (DIAPASÓN)
# =============================================================================
# En GuitarSet (.jams), data_source "0".."5" está indexado desde la cuerda más grave
# (6.ª cuerda, E2 = 40 MIDI) hasta la cuerda más aguda (1.ª cuerda, E4 = 64 MIDI).
NUM_STRINGS: int = 6
NUM_FRETS: int = 20                    # Trastes 0 (al aire) al 19 inclusive
MAX_FRET: int = NUM_FRETS - 1          # 19

# Notas MIDI de las 6 cuerdas al aire ordenadas por string_idx in {0, 1, 2, 3, 4, 5}:
# string_idx=0 -> 6.ª cuerda (E2=40)
# string_idx=1 -> 5.ª cuerda (A2=45)
# string_idx=2 -> 4.ª cuerda (D3=50)
# string_idx=3 -> 3.ª cuerda (G3=55)
# string_idx=4 -> 2.ª cuerda (B3=59)
# string_idx=5 -> 1.ª cuerda (E4=64)
OPEN_STRING_MIDI: Tuple[int, ...] = (40, 45, 50, 55, 59, 64)
STRING_NAMES: Tuple[str, ...] = (
    "Cuerda 6 (E2)",
    "Cuerda 5 (A2)",
    "Cuerda 4 (D3)",
    "Cuerda 3 (G3)",
    "Cuerda 2 (B3)",
    "Cuerda 1 (E4)",
)

# Rango total de notas MIDI posibles en el diapasón (E2=40 hasta B5=83)
MIN_GUITAR_MIDI: int = OPEN_STRING_MIDI[0]                 # 40 (E2)
MAX_GUITAR_MIDI: int = OPEN_STRING_MIDI[-1] + MAX_FRET     # 83 (B5)

# Codificación de las 121 clases:
#   - Clase 0: Silencio / Sin nota activa (SILENCE_CLASS_ID)
#   - Clases 1..120: string_idx * 20 + fret + 1
SILENCE_CLASS_ID: int = 0
NUM_CLASSES: int = 1 + (NUM_STRINGS * NUM_FRETS)           # 121 clases


# =============================================================================
# 5. PARÁMETROS DEL BASELINE HEURÍSTICO pYIN (MÓDULO 3 - OE3)
# =============================================================================
PYIN_FMIN_NOTE: str = "D2"             # ~73.42 Hz (un tono bajo E2=82.41 Hz para margen)
PYIN_FMAX_NOTE: str = "C6"             # ~1046.50 Hz (sobre B5=987.77 Hz)


# =============================================================================
# 6. HIPERPARÁMETROS DE ENTRENAMIENTO DE LA CNN (MÓDULO 2 - OE2)
# =============================================================================
SEED: int = 42
BATCH_SIZE: int = 256
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
EPOCHS: int = 40
EARLY_STOPPING_PATIENCE: int = 8
DROPOUT_RATE: float = 0.30
NUM_WORKERS: int = 2

BEST_MODEL_PATH: Path = MODELS_DIR / "best_tab_cnn.pt"
TRAINING_HISTORY_CSV: Path = RESULTS_DIR / "training_history.csv"
METRICS_COMPARISON_CSV: Path = RESULTS_DIR / "metrics_comparison.csv"
METRICS_COMPARISON_MD: Path = RESULTS_DIR / "metrics_comparison.md"
FIGURE_DPI: int = 300


# =============================================================================
# 7. FUNCIONES BIYECTIVAS DE CODIFICACIÓN / DECODIFICACIÓN DEL DIAPASÓN
# =============================================================================
@dataclass(frozen=True)
class TabPosition:
    """Representa el estado físico de una trama en el diapasón."""
    class_id: int
    is_active: bool
    string_idx: Optional[int]      # 0 (6.ª cuerda, E2) a 5 (1.ª cuerda, E4), o None si silencio
    string_number: Optional[int]   # 6 (E2) a 1 (E4) en notación estándar de guitarra, o None
    fret: Optional[int]            # 0 a 19, o None si silencio
    midi_note: Optional[int]       # 40 a 83, o None si silencio


def encode_tab_class(string_idx: Optional[int], fret: Optional[int]) -> int:
    """
    Convierte un par (string_idx, fret) en su clase entera dentro de [0, 120].
    - Si string_idx es None o fret es None -> devuelve 0 (Silencio).
    - string_idx in {0, 1, 2, 3, 4, 5} (0 = 6.ª cuerda E2, ..., 5 = 1.ª cuerda E4).
    - fret in {0, ..., 19}.
    """
    if string_idx is None or fret is None:
        return SILENCE_CLASS_ID
    if not (0 <= string_idx < NUM_STRINGS):
        raise ValueError(f"string_idx fuera de rango [0, {NUM_STRINGS - 1}]: {string_idx}")
    if not (0 <= fret < NUM_FRETS):
        raise ValueError(f"fret fuera de rango [0, {NUM_FRETS - 1}]: {fret}")
    return (string_idx * NUM_FRETS) + fret + 1


def decode_tab_class(class_id: int) -> TabPosition:
    """
    Decodifica un identificador de clase en [0, 120] hacia su posición física exacta
    (cuerda, traste y nota MIDI).
    """
    if not (0 <= class_id < NUM_CLASSES):
        raise ValueError(f"class_id fuera de rango [0, {NUM_CLASSES - 1}]: {class_id}")

    if class_id == SILENCE_CLASS_ID:
        return TabPosition(
            class_id=SILENCE_CLASS_ID,
            is_active=False,
            string_idx=None,
            string_number=None,
            fret=None,
            midi_note=None,
        )

    zero_based = class_id - 1
    string_idx = zero_based // NUM_FRETS
    fret = zero_based % NUM_FRETS
    string_number = NUM_STRINGS - string_idx  # 0 -> Cuerda 6 (E2), 5 -> Cuerda 1 (E4)
    midi_note = OPEN_STRING_MIDI[string_idx] + fret

    return TabPosition(
        class_id=class_id,
        is_active=True,
        string_idx=string_idx,
        string_number=string_number,
        fret=fret,
        midi_note=midi_note,
    )


def ensure_project_directories() -> None:
    """Garantiza que todas las carpetas requeridas por el proyecto existan."""
    for directory in (
        DATA_DIR,
        RAW_DIR,
        ANNOTATION_DIR,
        AUDIO_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        RESULTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def verify_raw_dataset() -> Dict[str, object]:
    """
    Inspecciona las carpetas data/raw/annotation y data/raw/audio_mono-mic,
    filtra exclusivamente las pistas *_solo y verifica el emparejamiento 1 a 1
    por cada guitarrista (00 al 05).
    """
    solo_jams = sorted(ANNOTATION_DIR.glob(f"*{TRACK_MODE_FILTER}.jams"))
    solo_wavs = sorted(AUDIO_DIR.glob(f"*{TRACK_MODE_FILTER}_mic.wav"))

    jams_by_stem: Dict[str, Path] = {p.stem: p for p in solo_jams}
    wavs_by_stem: Dict[str, Path] = {
        p.stem.replace("_mic", ""): p for p in solo_wavs
    }

    matched_stems = sorted(set(jams_by_stem.keys()) & set(wavs_by_stem.keys()))
    counts_by_player: Dict[str, int] = {player: 0 for player in ALL_PLAYERS}
    for stem in matched_stems:
        player_id = stem.split("_")[0]
        if player_id in counts_by_player:
            counts_by_player[player_id] += 1

    return {
        "annotation_dir_exists": ANNOTATION_DIR.exists(),
        "audio_dir_exists": AUDIO_DIR.exists(),
        "total_solo_jams": len(solo_jams),
        "total_solo_wavs": len(solo_wavs),
        "matched_solo_pairs": len(matched_stems),
        "counts_by_player": counts_by_player,
        "train_tracks": sum(counts_by_player[p] for p in TRAIN_PLAYERS),
        "val_tracks": sum(counts_by_player[p] for p in VAL_PLAYERS),
        "test_tracks": sum(counts_by_player[p] for p in TEST_PLAYERS),
    }


if __name__ == "__main__":
    ensure_project_directories()
    summary = verify_raw_dataset()
    print("=" * 70)
    print("VERIFICACIÓN DE CONFIGURACIÓN Y DATASET (MONOPHONIC GUITAR AMT)")
    print("=" * 70)
    print(f"PROJECT_ROOT   : {PROJECT_ROOT}")
    print(f"ANNOTATION_DIR : {ANNOTATION_DIR} (existe={summary['annotation_dir_exists']})")
    print(f"AUDIO_DIR      : {AUDIO_DIR} (existe={summary['audio_dir_exists']})")
    print(f"PROCESSED_DIR  : {PROCESSED_DIR}")
    print(f"MODELS_DIR     : {MODELS_DIR}")
    print(f"RESULTS_DIR    : {RESULTS_DIR}")
    print("-" * 70)
    print(f"Archivos *_solo.jams encontrados    : {summary['total_solo_jams']}")
    print(f"Archivos *_solo_mic.wav encontrados : {summary['total_solo_wavs']}")
    print(f"Pares monofónicos emparejados       : {summary['matched_solo_pairs']}")
    print(f"Distribución por guitarrista        : {summary['counts_by_player']}")
    print(f"Split -> Train ({TRAIN_PLAYERS}): {summary['train_tracks']} pistas | "
          f"Val ({VAL_PLAYERS}): {summary['val_tracks']} pistas | "
          f"Test ({TEST_PLAYERS}): {summary['test_tracks']} pistas")
    print("=" * 70)
