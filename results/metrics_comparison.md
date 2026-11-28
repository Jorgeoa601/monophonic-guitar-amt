# Resultados Experimentales Comparativos — Sistema AMT Monofónico a Tablatura (CINF200)

**Conjunto de Prueba Independiente (*Player-Split*):** Guitarrista `05` (30 pistas monofónicas `*_solo`, 39,380 tramas temporales, ~15.2 minutos de audio no visto en entrenamiento ni validación).

---

## 1. Tabla Comparativa Global de Métricas (CNN vs. Baseline Heurístico)

| Modelo                                        |   Pitch Precision (%) |   Pitch Recall (%) |   Pitch F1-Score (%) |   Tablature Precision (%) |   Tablature Recall (%) |   Tablature F1-Score (%) |   String Disambiguation Acc. (%) |   Overall Frame Acc. (%) |
|:----------------------------------------------|----------------------:|-------------------:|---------------------:|--------------------------:|-----------------------:|-------------------------:|---------------------------------:|-------------------------:|
| Baseline Heurístico (pYIN + Lowest-Fret Rule) |                 72.02 |              90.44 |                80.18 |                     15.78 |                  19.81 |                    17.57 |                            21.91 |                    29.56 |
| MonophonicTabCNN (Propuesto - CQT 192x9)      |                 83.14 |              93.91 |                88.2  |                     71.85 |                  81.16 |                    76.22 |                            86.42 |                    77.59 |
| Diferencia Absoluta (CNN - Baseline) [pp]     |                 11.12 |               3.47 |                 8.01 |                     56.07 |                  61.35 |                    58.66 |                            64.52 |                    48.03 |

---

## 2. Desempeño de Desambiguación Tímbrica por Cuerda (Cuerdas 1 a 6)

| Cuerda        |   Tramas Activas (Test) |   Baseline String Disamb. (%) |   CNN String Disamb. (%) |   Delta Disamb. (pp) |   Baseline Tab Recall (%) |   CNN Tab Recall (%) |   Delta Tab Recall (pp) |
|:--------------|------------------------:|------------------------------:|-------------------------:|---------------------:|--------------------------:|---------------------:|------------------------:|
| Cuerda 1 (E4) |                    4660 |                        100    |                    90.95 |                -9.05 |                     88    |                82.19 |                   -5.82 |
| Cuerda 2 (B3) |                    8216 |                          4.22 |                    87.68 |                83.46 |                      3.82 |                82.21 |                   78.38 |
| Cuerda 3 (G3) |                    8051 |                          0.62 |                    93.67 |                93.05 |                      0.57 |                89.77 |                   89.19 |
| Cuerda 4 (D3) |                    3579 |                         12.37 |                    72.53 |                60.16 |                     11.2  |                68.09 |                   56.89 |
| Cuerda 5 (A2) |                    1103 |                         20.28 |                    54.16 |                33.88 |                     18.5  |                51.95 |                   33.45 |
| Cuerda 6 (E2) |                     113 |                         29.41 |                    50.46 |                21.05 |                     26.55 |                48.67 |                   22.12 |

---

## 3. Desempeño Comparativo por Estilo Musical (Promedio sobre las 30 pistas de prueba)

| Estilo Musical         |   Pistas (Test) |   Baseline Pitch F1 (%) |   CNN Pitch F1 (%) |   Baseline Tab F1 (%) |   CNN Tab F1 (%) |   Baseline String Disamb. (%) |   CNN String Disamb. (%) |
|:-----------------------|----------------:|------------------------:|-------------------:|----------------------:|-----------------:|------------------------------:|-------------------------:|
| Bossa Nova (BN)        |               6 |                   77.6  |              86.2  |                 10.74 |            71.68 |                         13.56 |                    83.09 |
| Funk                   |               6 |                   82.43 |              89.03 |                 19.37 |            77.25 |                         22.67 |                    86.76 |
| Jazz                   |               6 |                   74.53 |              84.76 |                 16.16 |            70.5  |                         21.57 |                    83.33 |
| Rock                   |               6 |                   81.84 |              90.52 |                 16.26 |            82.67 |                         19.45 |                    91.16 |
| Singer-Songwriter (SS) |               6 |                   80.45 |              88.02 |                 21.45 |            75.69 |                         27.13 |                    85.98 |

---

## 4. Validación Estadística de la Hipótesis de Investigación ($N = 30$ pistas pareadas)

- **Tablature F1-Score por pista (Media ± DE):**
  - Baseline Heurístico (`pYIN` + *Lowest-Fret Rule*): `16.79% ± 12.82%`
  - `MonophonicTabCNN` (Propuesto): `75.56% ± 9.98%`
  - *Prueba $t$ de Student pareada:* $t = 22.0584$, $p = 1.1358e-19$
  - *Prueba de rangos con signo de Wilcoxon:* $W = 0.0$, $p = 1.8626e-09$
- **String Disambiguation Accuracy por pista (Media ± DE):**
  - Baseline Heurístico: `20.87% ± 15.50%`
  - `MonophonicTabCNN`: `86.06% ± 8.40%`
  - *Prueba $t$ de Student pareada:* $t = 20.2547$, $p = 1.1647e-18$
  - *Prueba de rangos con signo de Wilcoxon:* $W = 0.0$, $p = 1.8626e-09$
