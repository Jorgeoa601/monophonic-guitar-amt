"""
Módulo 2 (OE2): Arquitectura de la Red Neuronal Convolucional `MonophonicTabCNN`.

Diseño inspirado en TabCNN (Wiggins & Kim, ISMIR 2019) adaptado al dominio monofónico:
- Entrada: Tensores CQT de dimensión `(Batch, 1, 192, 9)` (8 octavas x 24 bins/octava, 9 tramas).
- Preprocesamiento interno de canal dual: concatena la energía CQT absoluta [0, 1] con el
  contraste espectral normalizado por ventana (invariante al volumen del intérprete).
- Bloques Convolucionales: Capas `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d` + `Dropout2d`
  diseñadas para capturar tanto la resolución de semitono (f0) como la estructura de sobretonos
  e inarmonicidad de cada cuerda a lo largo de las 8 octavas.
- Cabeza de Clasificación: Capas `Linear` (Dense) que predicen las 121 clases del diapasón
  (Silencio + 6 cuerdas x 20 trastes), apoyadas por cabezas auxiliares de Cuerda (7 clases)
  y Altura MIDI (45 clases) para desambiguación tímbrica coherente.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    DROPOUT_RATE,
    MIN_GUITAR_MIDI,
    NUM_CLASSES,
    NUM_FRETS,
    NUM_STRINGS,
    OPEN_STRING_MIDI,
)


def _build_class_to_string_and_pitch_maps() -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construye los tensores de mapeo estático para las 121 clases:
      - class_to_string[c] in [0..6]  (0 = silencio, 1..6 = string_idx + 1)
      - class_to_pitch[c]  in [0..44] (0 = silencio, 1..44 = midi_note - 39)
    """
    c_to_s = np.zeros(NUM_CLASSES, dtype=np.int64)
    c_to_p = np.zeros(NUM_CLASSES, dtype=np.int64)

    for s_idx in range(NUM_STRINGS):
        open_midi = OPEN_STRING_MIDI[s_idx]
        for fret in range(NUM_FRETS):
            c_id = (s_idx * NUM_FRETS) + fret + 1
            midi_note = open_midi + fret
            c_to_s[c_id] = s_idx + 1
            c_to_p[c_id] = midi_note - (MIN_GUITAR_MIDI - 1)

    return torch.from_numpy(c_to_s), torch.from_numpy(c_to_p)


class ConvBlock(nn.Module):
    """
    Bloque convolucional doble con BatchNorm2d, activación ReLU, MaxPool2d y Dropout.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_1: Tuple[int, int] = (5, 3),
        kernel_2: Tuple[int, int] = (3, 3),
        pool_size: Tuple[int, int] = (2, 1),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        pad_1 = (kernel_1[0] // 2, kernel_1[1] // 2)
        pad_2 = (kernel_2[0] // 2, kernel_2[1] // 2)

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_1, padding=pad_1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_2, padding=pad_2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MonophonicTabCNN(nn.Module):
    """
    Red Neuronal Convolucional para Transcripción Automática de Guitarra Monofónica a Tablatura.

    Entrada:
        x: Tensor de forma `(Batch, 1, 192, 9)`
    Salidas:
        En modo inferencia estándar (`return_aux=False`):
            logits_121: Tensor `(Batch, 121)` con los logits de las 121 clases.
        En modo entrenamiento/decodificación conjunta (`return_aux=True`):
            Diccionario con `tab_logits` (B, 121), `string_logits` (B, 7) y `pitch_logits` (B, 45).
    """

    def __init__(self, dropout_rate: float = DROPOUT_RATE) -> None:
        super().__init__()

        # Registrar mapas estáticos de correspondencia física entre las 121 clases, cuerdas y notas MIDI
        c_to_s, c_to_p = _build_class_to_string_and_pitch_maps()
        self.register_buffer("class_to_string", c_to_s)
        self.register_buffer("class_to_pitch", c_to_p)

        # Bloque 1: (B, 2, 192, 9) -> (B, 32, 96, 9) — Resolución de 1 semitono por bin
        self.conv_block1 = ConvBlock(
            in_channels=2,
            out_channels=32,
            kernel_1=(5, 3),
            kernel_2=(3, 3),
            pool_size=(2, 1),
            dropout=0.10,
        )

        # Bloque 2: (B, 32, 96, 9) -> (B, 64, 48, 3) — Extracción de intervalos armónicos
        self.conv_block2 = ConvBlock(
            in_channels=32,
            out_channels=64,
            kernel_1=(5, 3),
            kernel_2=(3, 3),
            pool_size=(2, 3),
            dropout=0.15,
        )

        # Bloque 3: (B, 64, 48, 3) -> (B, 128, 24, 1) — Envolvente tímbrica multi-octava
        self.conv_block3 = ConvBlock(
            in_channels=64,
            out_channels=128,
            kernel_1=(5, 3),
            kernel_2=(3, 3),
            pool_size=(2, 3),
            dropout=0.20,
        )

        # Dimensión aplanada: 128 canales x 24 bandas frecuenciales x 1 trama = 3072
        self.flat_dim = 128 * 24 * 1

        # Tronco denso compartido (Feature Embedding del Diapasón)
        self.shared_fc = nn.Sequential(
            nn.Linear(self.flat_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.8),
        )

        # Cabeza principal: 121 clases (Silencio + 6 cuerdas x 20 trastes)
        self.tab_head = nn.Linear(256, NUM_CLASSES)

        # Cabezas auxiliares para regularización multitarea (Cuerda física y Nota MIDI)
        self.string_head = nn.Linear(256, NUM_STRINGS + 1)  # 7 clases: 0=Silencio, 1..6=Cuerda
        self.pitch_head = nn.Linear(256, 45)                # 45 clases: 0=Silencio, 1..44=MIDI 40..83

    def _build_dual_channel_input(self, x: torch.Tensor) -> torch.Tensor:
        """
        A partir del tensor `(B, 1, 192, 9)`, genera un tensor de 2 canales `(B, 2, 192, 9)`:
          - Canal 0: Magnitud CQT absoluta en [0, 1] (preserva umbral de silencio vs. activo).
          - Canal 1: Magnitud CQT estandarizada por ventana (media 0, varianza 1), invariante
            a diferencias de ganancia o distancia al micrófono entre distintos guitarristas.
        """
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
        x_norm = (x - mean) / std
        return torch.cat([x, x_norm], dim=1)

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        x_dual = self._build_dual_channel_input(x)
        h = self.conv_block1(x_dual)
        h = self.conv_block2(h)
        h = self.conv_block3(h)
        h = torch.flatten(h, start_dim=1)
        emb = self.shared_fc(h)

        tab_logits = self.tab_head(emb)
        if not return_aux:
            return tab_logits

        string_logits = self.string_head(emb)
        pitch_logits = self.pitch_head(emb)
        return {
            "tab_logits": tab_logits,
            "string_logits": string_logits,
            "pitch_logits": pitch_logits,
        }

    def compute_joint_class_logits(
        self,
        x: torch.Tensor,
        alpha_string: float = 0.45,
        alpha_pitch: float = 0.55,
    ) -> torch.Tensor:
        """
        Combina los log-probabilidades de la cabeza de 121 clases con las cabezas de
        cuerda (7 clases) y altura tonal MIDI (45 clases) respetando la biyección física
        del diapasón:
            score(c) = log P_tab(c) + alpha_s * log P_string(s(c)) + alpha_p * log P_pitch(p(c))
        """
        out = self.forward(x, return_aux=True)
        assert isinstance(out, dict)

        log_p_tab = F.log_softmax(out["tab_logits"], dim=-1)         # (B, 121)
        log_p_str = F.log_softmax(out["string_logits"], dim=-1)      # (B, 7)
        log_p_pit = F.log_softmax(out["pitch_logits"], dim=-1)       # (B, 45)

        # Mapear log_p_str y log_p_pit hacia las 121 clases mediante indexación vectorizada
        mapped_str = log_p_str[:, self.class_to_string]              # (B, 121)
        mapped_pit = log_p_pit[:, self.class_to_pitch]               # (B, 121)

        joint_scores = log_p_tab + (alpha_string * mapped_str) + (alpha_pitch * mapped_pit)
        return joint_scores


def count_trainable_parameters(model: nn.Module) -> int:
    """Retorna el número total de parámetros entrenables de la red."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
