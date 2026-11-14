"""
Dataset de PyTorch para el entrenamiento y evaluación de la TabCNN Monofónica (OE2).

Carga los archivos `.npz` preprocesados de `data/processed/<split>/`, construye las
ventanas contextuales de dimensión `(1, 192, 9)` centradas en cada trama `t` (sin
cruzar bordes entre pistas distintas) y entrega las etiquetas alineadas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    BATCH_SIZE,
    CONTEXT_WINDOW,
    HALF_CONTEXT,
    MIN_GUITAR_MIDI,
    N_BINS,
    NUM_CLASSES,
    PROCESSED_DIR,
)
from src.preprocessing import build_all_context_windows, discover_solo_tracks


class GuitarSetTabDataset(Dataset):
    """
    Dataset en memoria de ventanas contextuales CQT (1, 192, 9) y etiquetas de tablatura.

    Atributos principales:
      - windows      : np.ndarray (N, 192, 9) float32 en [0, 1]
      - class_ids    : np.ndarray (N,) int64 en [0, 120] (0=silencio, 1..120=cuerda×traste)
      - string_labels: np.ndarray (N,) int64 en [0, 6]   (0=silencio, 1..6=string_idx+1)
      - pitch_labels : np.ndarray (N,) int64 en [0, 44]  (0=silencio, 1..44=midi_note-39)
    """

    def __init__(
        self,
        split: str,
        augment: bool = False,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Split inválido '{split}'. Debe ser 'train', 'val' o 'test'.")

        self.split = split
        self.augment = augment

        all_tracks = discover_solo_tracks()
        split_tracks = [t for t in all_tracks if t.split == split]
        if not split_tracks:
            raise RuntimeError(f"No se encontraron pistas para la partición '{split}'.")

        windows_list: List[np.ndarray] = []
        class_id_list: List[np.ndarray] = []
        string_label_list: List[np.ndarray] = []
        pitch_label_list: List[np.ndarray] = []
        track_slices: List[Tuple[str, int, int]] = []

        cursor = 0
        for track in split_tracks:
            if not track.processed_path.exists():
                raise FileNotFoundError(
                    f"No existe el tensor procesado: {track.processed_path}. "
                    f"Ejecuta primero `python -m src.preprocessing --all`."
                )

            data = np.load(track.processed_path)
            cqt_norm = data["cqt_norm"].astype(np.float32)  # (192, T)
            class_id = data["class_id"].astype(np.int64)    # (T,)
            string_idx = data["string_idx"].astype(np.int64)# (T,) en [-1, 0..5]
            midi_note = data["midi_note"].astype(np.int64)  # (T,) en [0, 40..83]

            # Construir ventanas deslizantes (T, 192, 9) con zero-padding aislado por pista
            track_windows = np.ascontiguousarray(
                build_all_context_windows(cqt_norm, context_window=CONTEXT_WINDOW),
                dtype=np.float32,
            )

            # Etiquetas auxiliares coherentes:
            # string_label: 0 = silencio, 1..6 = string_idx + 1
            s_label = np.where(class_id > 0, string_idx + 1, 0).astype(np.int64)
            # pitch_label: 0 = silencio, 1..44 = midi_note - 39 (para MIDI 40..83)
            p_label = np.where(
                class_id > 0, np.clip(midi_note - (MIN_GUITAR_MIDI - 1), 1, 44), 0
            ).astype(np.int64)

            n_frames = len(class_id)
            windows_list.append(track_windows)
            class_id_list.append(class_id)
            string_label_list.append(s_label)
            pitch_label_list.append(p_label)
            track_slices.append((track.track_id, cursor, cursor + n_frames))
            cursor += n_frames

        self.windows = np.concatenate(windows_list, axis=0)            # (N, 192, 9)
        self.class_ids = np.concatenate(class_id_list, axis=0)         # (N,)
        self.string_labels = np.concatenate(string_label_list, axis=0) # (N,)
        self.pitch_labels = np.concatenate(pitch_label_list, axis=0)   # (N,)
        self.track_slices = track_slices

        # Pre-crear rampa frecuencial para inclinación espectral (spectral tilt) en entrenamiento
        self._freq_ramp = np.linspace(-1.0, 1.0, N_BINS, dtype=np.float32).reshape(N_BINS, 1)

    def __len__(self) -> int:
        return int(len(self.class_ids))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        win = self.windows[idx]  # (192, 9)

        if self.augment:
            win = win.copy()
            # 1. Perturbación aleatoria de ganancia global (+-6 dB -> +-0.075 en escala [0, 1])
            gain_shift = np.random.uniform(-0.075, 0.075)
            # 2. Inclinación espectral leve (simula variaciones de micrófono/cuerpo entre guitarristas)
            tilt_slope = np.random.uniform(-0.04, 0.04)
            # 3. Ruido gaussiano débil en el piso acústico
            noise = np.random.normal(0.0, 0.008, size=win.shape).astype(np.float32)

            win = np.clip(win + gain_shift + (tilt_slope * self._freq_ramp) + noise, 0.0, 1.0)

        # Añadir dimensión de canal -> (1, 192, 9)
        x_tensor = torch.from_numpy(win).unsqueeze(0)
        y_tab = torch.tensor(self.class_ids[idx], dtype=torch.long)
        y_str = torch.tensor(self.string_labels[idx], dtype=torch.long)
        y_pit = torch.tensor(self.pitch_labels[idx], dtype=torch.long)

        return x_tensor, y_tab, y_str, y_pit

    def compute_class_weights(self, power: float = 0.35) -> torch.Tensor:
        """
        Calcula pesos suavizados para las 121 clases usando frecuencia inversa elevada a `power`
        (por defecto 0.35) para mitigar el desbalance entre la clase de silencio / cuerdas frecuentes
        y posiciones altas del mástil sin desestabilizar el gradiente.
        """
        counts = np.bincount(self.class_ids, minlength=NUM_CLASSES).astype(np.float64)
        # Para clases no observadas en train, usar el conteo mediano para evitar pesos extremos
        positive_counts = counts[counts > 0]
        median_count = float(np.median(positive_counts)) if len(positive_counts) > 0 else 1.0
        safe_counts = np.where(counts > 0, counts, median_count)

        weights = (median_count / safe_counts) ** power
        weights = np.clip(weights, 0.4, 3.0)
        weights = weights / np.mean(weights)
        return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    batch_size: int = BATCH_SIZE,
) -> Tuple[DataLoader, DataLoader, DataLoader, GuitarSetTabDataset, GuitarSetTabDataset, GuitarSetTabDataset]:
    """
    Construye los datasets y DataLoaders de entrenamiento, validación y prueba.
    """
    train_ds = GuitarSetTabDataset(split="train", augment=True)
    val_ds = GuitarSetTabDataset(split="val", augment=False)
    test_ds = GuitarSetTabDataset(split="test", augment=False)

    use_pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin,
    )

    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
