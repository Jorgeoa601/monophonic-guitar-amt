# Monophonic Guitar AMT to Tablature (`monophonic-guitar-amt`)

Proyecto de tesis de Ingeniería en Informática (curso **CINF200**): **Sistema de Transcripción Automática de Música (AMT) para guitarra acústica a tablatura**, enfocado estrictamente en interpretaciones **monofónicas** (una sola nota a la vez) sobre el dataset público **GuitarSet (v1.1.0)**.

---

## 1. Propósito Científico e Hipótesis

El objetivo experimental es responder a la siguiente pregunta de investigación:

> *"¿Es posible, mediante el entrenamiento de una Red Neuronal Convolucional (CNN) sobre representaciones de Transformada de Q Constante (CQT) en señales monofónicas de GuitarSet, discriminar los armónicos tímbricos de cada cuerda para predecir la posición física exacta (cuerda y traste), logrando una precisión significativamente superior a la de un modelo heurístico basado únicamente en la frecuencia fundamental ($f_0$)?"*

Para responderla, se contrastan dos enfoques sobre una partición estricta por intérprete (*Player-Split*, sin *Data Leakage*):
1. **Baseline Heurístico (OE3):** Estimación de frecuencia fundamental $f_0$ mediante `librosa.pyin` + regla determinista del traste más bajo (*Lowest-Fret Rule*).
2. **Deep Learning (OE2):** Red Neuronal Convolucional en PyTorch inspirada en *TabCNN* adaptada al dominio monofónico (`121` clases: silencio + `6 cuerdas × 20 trastes`), entrenada con aceleración CUDA.

---

## 2. Dataset y Partición (*Player-Split*)

- **Fuente:** [GuitarSet v1.1.0](https://guitarset.weebly.com/) (`annotation/` y `audio_mono-mic/`).
- **Alcance:** Exclusivamente las **180 pistas monofónicas (`*_solo`)** grabadas con micrófono (`*_solo_mic.wav`), descartando las pistas de acompañamiento (`*_comp`).
- **Partición sin *Data Leakage*:**
  - **Train:** Guitarristas `00`, `01`, `02`, `03` (120 pistas, 157,520 tramas).
  - **Validation:** Guitarrista `04` (30 pistas, 39,380 tramas).
  - **Test (Evaluación ciega):** Guitarrista `05` (30 pistas, 39,380 tramas).

> **Nota:** La carpeta `data/` (audios originales y tensores `.npz` procesados) y `.venv/` están excluidos del repositorio mediante `.gitignore`.

---

## 3. Estructura del Repositorio

```text
monophonic-guitar-amt/
├── data/                  # (Ignorado en Git) Audios GuitarSet y tensores CQT .npz
│   ├── raw/
│   │   ├── annotation/    # Archivos .jams originales
│   │   └── audio_mono-mic/# Audios .wav de micrófono
│   └── processed/         # Tensores CQT (192xT) y etiquetas alineadas por split
├── models/                # Checkpoints .pt/.pth (ignorados en Git)
├── results/               # Tablas CSV/MD y figuras científicas a 300 DPI
├── src/
│   ├── __init__.py
│   ├── config.py          # Rutas, constantes musicales, parámetros CQT y split
│   ├── preprocessing.py   # Módulo 1 (OE1): CQT (192x9) y alineación JAMS
│   ├── metrics.py         # Métricas compartidas (Pitch, Tablatura, Desambiguación)
│   ├── baseline.py        # Módulo 3 (OE3): pYIN + Lowest-Fret Rule
│   ├── dataset.py         # Dataset PyTorch de ventanas CQT (1, 192, 9)
│   ├── model.py           # Módulo 2 (OE2): Arquitectura MonophonicTabCNN
│   └── train.py           # Entrenamiento CUDA, Early Stopping y evaluación Test
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Estado Actual de Desarrollo (Por Fases)

- [x] **Fase 1:** Estructura del proyecto, `.gitignore`, `requirements.txt` y `src/config.py`.
- [x] **Fase 2 (OE1):** Preprocesamiento CQT (`22050 Hz`, `192 bins`, `hop_length=512`, ventanas `192×9`), alineación trama a trama con anotaciones `.jams` de las 180 pistas `_solo`, exportación de `results/dataset_summary.csv` y gráfico `results/cqt_vs_tablature_sample.png`.
- [x] **Fase 3 (OE3):** Implementación y evaluación del Baseline Heurístico (`pYIN` + *Lowest-Fret Rule*) sobre el guitarrista de prueba `05` (`Pitch F1: 80.18%`, `Tab F1: 17.57%`, `String Disambiguation: 21.91%`).
- [x] **Fase 4 (OE2):** Arquitectura `MonophonicTabCNN` y entrenamiento en GPU RTX 4060 (`Pitch F1: 88.20%`, `Tab F1: 76.22%`, `String Disambiguation: 86.42%` en Test Set `05`).
- [ ] **Fase 5 (OE4):** Evaluación comparativa final y generación de gráficos 300 DPI para la tesis.

---

## 5. Uso Rápido (Módulos Implementados)

```bash
# Verificar rutas, split y pares *_solo en data/raw/
python -m src.config

# Probar preprocesamiento en una pista y generar gráfico CQT vs. Tablatura
python -m src.preprocessing --sample

# Preprocesar las 180 pistas monofónicas hacia data/processed/
python -m src.preprocessing --all
```
