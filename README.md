# Monophonic Guitar AMT to Tablature (`monophonic-guitar-amt`)

Proyecto de tesis de Ingeniería en Informática (curso **CINF200**): **Sistema de Transcripción Automática de Música (AMT) para guitarra acústica a tablatura**, enfocado estrictamente en interpretaciones **monofónicas** (una sola nota a la vez) sobre el dataset público **GuitarSet (v1.1.0)**.

---

## 1. Propósito Científico e Hipótesis

El objetivo experimental es responder a la siguiente pregunta de investigación:

> *"¿Es posible, mediante el entrenamiento de una Red Neuronal Convolucional (CNN) sobre representaciones de Transformada de Q Constante (CQT) en señales monofónicas de GuitarSet, discriminar los armónicos tímbricos de cada cuerda para predecir la posición física exacta (cuerda y traste), logrando una precisión significativamente superior a la de un modelo heurístico basado únicamente en la frecuencia fundamental ($f_0$)?"*

Para responderla, se contrastan dos enfoques sobre una partición estricta por intérprete (*Player-Split*, sin *Data Leakage*):
1. **Baseline Heurístico (OE3):** Estimación de frecuencia fundamental $f_0$ mediante `librosa.pyin` + regla determinista del traste más bajo (*Lowest-Fret Rule*).
2. **Deep Learning (OE2):** Red Neuronal Convolucional en PyTorch (`MonophonicTabCNN`) inspirada en *TabCNN* adaptada al dominio monofónico (`121` clases: silencio + `6 cuerdas × 20 trastes`), entrenada sobre espectrogramas contextuales CQT (`192 × 9`) con aceleración CUDA (NVIDIA GeForce RTX 4060).

---

## 2. Dataset y Partición (*Player-Split*)

- **Fuente:** [GuitarSet v1.1.0](https://guitarset.weebly.com/) (`annotation/` y `audio_mono-mic/`).
- **Alcance:** Exclusivamente las **180 pistas monofónicas (`*_solo`)** grabadas con micrófono (`*_solo_mic.wav`), descartando las pistas de acompañamiento (`*_comp`).
- **Partición sin *Data Leakage*:**
  - **Train:** Guitarristas `00`, `01`, `02`, `03` (120 pistas, 157,520 tramas).
  - **Validation:** Guitarrista `04` (30 pistas, 39,380 tramas).
  - **Test (Evaluación ciega):** Guitarrista `05` (30 pistas, 39,380 tramas).

> **Nota:** La carpeta `data/` (audios originales y tensores `.npz` procesados), `.venv/` y los checkpoints pesados (`models/*.pt`) están excluidos del repositorio mediante `.gitignore`.

---

## 3. Resultados Experimentales en el Conjunto de Prueba (Guitarrista `05`)

| Modelo | Pitch Precision (%) | Pitch Recall (%) | **Pitch F1 (%)** | Tab Precision (%) | Tab Recall (%) | **Tablature F1 (%)** | **String Disambiguation Acc. (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Heurístico (`pYIN` + *Lowest-Fret Rule*)** | 72.02 | 90.44 | 80.18 | 15.78 | 19.81 | 17.57 | 21.91 |
| **`MonophonicTabCNN` (Propuesto — CQT 192×9)** | **83.14** | **93.91** | **88.20** | **71.85** | **81.16** | **76.22** | **86.42** |
| **Diferencia Absoluta ($\Delta$ pp)** | **+11.12** | **+3.47** | **+8.01** | **+56.07** | **+61.35** | **+58.66** | **+64.52** |

- **Significancia estadística ($N = 30$ pistas de prueba pareadas):**
  - *Tablature F1:* Prueba $t$ pareada $t = 22.0584$ ($p = 1.14 \times 10^{-19}$); Wilcoxon $W = 0.0$ ($p = 1.86 \times 10^{-9}$).
  - *String Disambiguation Accuracy:* Prueba $t$ pareada $t = 20.2547$ ($p = 1.16 \times 10^{-18}$); Wilcoxon $W = 0.0$ ($p = 1.86 \times 10^{-9}$).

---

## 4. Estructura del Repositorio

```text
monophonic-guitar-amt/
├── data/                  # (Ignorado en Git) Audios GuitarSet y tensores CQT .npz
│   ├── raw/
│   │   ├── annotation/    # Archivos .jams originales
│   │   └── audio_mono-mic/# Audios .wav de micrófono
│   └── processed/         # Tensores CQT (192xT) y etiquetas alineadas por split
├── models/                # Checkpoints .pt/.pth (ignorados en Git)
├── results/               # Tablas CSV/MD y figuras científicas a 300 DPI
│   ├── cqt_vs_tablature_sample.png
│   ├── cnn_learning_curves.png
│   ├── string_confusion_matrices.png
│   ├── metrics_bar_comparison.png
│   ├── qualitative_tab_comparison_test.png
│   ├── metrics_comparison.csv
│   ├── metrics_comparison.md
│   ├── per_string_comparison.csv
│   ├── per_style_comparison.csv
│   ├── dataset_summary.csv
│   └── training_history.csv
├── src/
│   ├── __init__.py
│   ├── config.py          # Rutas, constantes musicales, parámetros CQT y split
│   ├── preprocessing.py   # Módulo 1 (OE1): CQT (192x9) y alineación JAMS
│   ├── metrics.py         # Métricas compartidas (Pitch, Tablatura, Desambiguación)
│   ├── baseline.py        # Módulo 3 (OE3): pYIN + Lowest-Fret Rule
│   ├── dataset.py         # Dataset PyTorch de ventanas CQT (1, 192, 9)
│   ├── model.py           # Módulo 2 (OE2): Arquitectura MonophonicTabCNN
│   ├── train.py           # Entrenamiento CUDA, Early Stopping y evaluación Test
│   └── evaluate.py        # Módulo 4 (OE4): Evaluación comparativa y gráficos 300 DPI
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Estado de Desarrollo (5 Fases Completadas)

- [x] **Fase 1:** Estructura del proyecto, `.gitignore`, `requirements.txt` y `src/config.py`.
- [x] **Fase 2 (OE1):** Preprocesamiento CQT (`22050 Hz`, `192 bins`, `hop_length=512`, ventanas `192×9`) y alineación trama a trama con anotaciones `.jams` de las 180 pistas `_solo`.
- [x] **Fase 3 (OE3):** Implementación y evaluación del Baseline Heurístico (`pYIN` + *Lowest-Fret Rule*) sobre el guitarrista de prueba `05`.
- [x] **Fase 4 (OE2):** Arquitectura `MonophonicTabCNN` y entrenamiento en GPU RTX 4060.
- [x] **Fase 5 (OE4):** Evaluación comparativa final, pruebas estadísticas y generación de todas las tablas (`CSV`/`Markdown`) y gráficos a 300 DPI en `results/`.

---

## 6. Reproducción del Pipeline Completo

```bash
# 1. Verificar rutas, split y pares *_solo en data/raw/
.venv\Scripts\python -m src.config

# 2. Preprocesar las 180 pistas monofónicas hacia data/processed/
.venv\Scripts\python -m src.preprocessing --all

# 3. Evaluar el modelo Baseline Heurístico (pYIN + Lowest-Fret Rule)
.venv\Scripts\python -m src.baseline

# 4. Entrenar MonophonicTabCNN en GPU y evaluar sobre el guitarrista 05
.venv\Scripts\python -m src.train

# 5. Generar tablas comparativas finales (CSV/MD) y figuras a 300 DPI
.venv\Scripts\python -m src.evaluate
```
