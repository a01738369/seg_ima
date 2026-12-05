# Segmentación de miotubos en imágenes de microscopía

Segmentación semántica binaria (miotubo / fondo) sobre el conjunto `vt`: 306 imágenes de
2592×1944 px en escala de grises, con etiquetas en formato YOLO-Seg y máscaras PNG.

El repositorio contiene el análisis exploratorio, un pipeline reproducible de datos (inventario,
partición sin fuga y conjuntos de trabajo) y cuatro enfoques de segmentación con un protocolo de
evaluación común:

| Enfoque | Salida | Dónde |
|---|---|---|
| Clásico: filtro de Sato + umbral + morfología | máscara | `src/myotubes/baseline.py` |
| Clasificador de píxeles: 6 características + HistGradientBoosting (HGB) | mapa de probabilidad | `src/myotubes/baseline.py` |
| YOLO11-seg (transferencia y *fine-tune*) | instancias | `scripts/train_yolo.py` |
| U-Net con encoder ResNet34 | mapa de probabilidad | `scripts/train_unet.py` |

## Resultados de referencia (validación, píxeles de la clase miotubo)

| Modelo | PR-AUC | Dice | Precisión | Recall |
|---|---|---|---|---|
| Clásico | 0.067 | 0.154 | 0.101 | 0.322 |
| HGB | 0.176 | 0.283 | 0.308 | 0.262 |
| U-Net (umbral 0.5) | 0.523 | 0.510 | 0.394 | 0.724 |
| U-Net (umbral F1 de validación) | 0.523 | 0.547 | 0.517 | 0.582 |
| YOLO11-seg *fine-tune* | mAP50 de máscara 0.476 | | | |

Los resultados de HGB y U-Net provienen de dos selecciones de validación distintas; la comparación
sobre las mismas 30 imágenes (PR-AUC: U-Net 0.524, YOLO 0.439, HGB 0.194) está en el informe.
Ningún modelo alcanza un desempeño alto, y la calidad de las etiquetas es el factor limitante
(ver «Notas sobre los datos»). Para anotación semiautomática se recomienda el HGB, por su bajo
coste computacional y porque su mapa de probabilidad permite elegir el umbral según cuánto se
quiera proponer.

### Evaluación final en test (29 imágenes, una sola vez)

| Modelo | PR-AUC | ROC-AUC | Dice | Precisión | Recall |
|---|---|---|---|---|---|
| HGB (umbral de entrenamiento) | 0.115 | 0.864 | 0.188 | 0.158 | 0.232 |
| U-Net (umbral 0.5) | 0.423 | 0.982 | 0.414 | 0.282 | 0.780 |
| U-Net (umbral F1 de validación) | 0.423 | 0.982 | 0.466 | 0.375 | 0.618 |
| YOLO11-seg *fine-tune* (confianza F1 de validación) | 0.427 | 0.957 | 0.458 | 0.336 | 0.720 |

Todos los modelos bajan respecto a validación; U-Net y YOLO quedan empatados y el HGB muy por debajo.
Detalle en `reports/test_eval/`.

## Estructura

```
myotubes-seg/
├── config.json                 # semilla, fracciones de partición, exclusiones, parámetros de la línea base
├── requirements.txt
├── src/myotubes/
│   ├── io.py                   # lectura de imágenes, máscaras y etiquetas YOLO
│   ├── manifest.py             # paso 1: inventario de los originales
│   ├── leakage.py              # duplicados (dHash), grupos y diagnóstico de fuga
│   ├── split.py                # paso 2: exclusiones, deduplicación y partición agrupada
│   ├── prepare.py              # paso 3: escribe sets/{train,val,test} a escala 0.5
│   ├── baseline.py             # línea base clásica y clasificador de píxeles (HGB)
│   ├── unet_data.py            # parches, aumentos y utilidades de la U-Net
│   └── metrics.py              # PR-AUC, ROC-AUC, IoU/Dice, matrices de confusión
├── scripts/
│   ├── run_pipeline.py         # originales -> manifest -> splits -> sets
│   ├── train_yolo.py           # entrena YOLO11-seg
│   ├── train_unet.py           # entrena la U-Net
│   ├── evaluate_yolo_pixels.py # métricas de píxel para YOLO
│   ├── evaluate_test.py        # evaluación final en test de HGB, U-Net y YOLO
│   └── report_figures/         # scripts de las figuras del informe
├── notebooks/
│   ├── 01_EDA_miotubos.ipynb           # análisis exploratorio
│   └── 02_pipeline_y_linea_base.ipynb  # pipeline, fuga, desbalance y línea base
├── Unet_resnet34/              # resultados de la corrida de referencia de la U-Net (CSV/JSON)
├── reports/
│   ├── reporte_latex/          # informe en LaTeX (comprimir la carpeta para Overleaf)
│   ├── presentacion/           # presentación (HTML y PDF)
│   ├── resumen_resultados.json # métricas de la línea base, fuga y desbalance
│   ├── metricas_por_imagen_val.csv
│   └── pares_duplicados.csv    # pares casi duplicados detectados
└── data/                       # no versionado: raw/vt (originales) y processed/ (salidas)
```

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Para entrenar con GPU NVIDIA conviene instalar `torch` con CUDA siguiendo
<https://pytorch.org/get-started/locally/> antes de `pip install -r requirements.txt`. Los
entrenamientos de YOLO y de la U-Net se hicieron en Google Colab.

## Datos

Los originales no se modifican. Copia la carpeta `vt` a `data/raw/vt` (o indica la ruta con
`--raw`); se acepta `vt/` o `vt/vt/`. Debe contener `images/`, `masks_png/` y `labels/`.

## 1. Pipeline de datos

```bash
python scripts/run_pipeline.py --config config.json --raw data/raw/vt
# o por pasos:
python scripts/run_pipeline.py --steps manifest split
python scripts/run_pipeline.py --steps prepare
```

| Paso | Entrada | Salida |
|---|---|---|
| `manifest` | `vt/images`, `masks_png`, `labels` | `data/processed/manifest.csv`: una fila por imagen con rutas, metadatos del nombre, estadísticas de máscara y etiquetas, y dHash |
| `split` | `manifest.csv` | `data/processed/splits/{train,val,test,all,descartadas,duplicate_pairs}.csv` |
| `prepare` | `splits/*.csv` y originales | `data/processed/sets/<split>/{images,masks}/*.png` y `sets/<split>.csv` (escala 0.5, máscara con vecino más cercano) |

Decisiones del paso `split` (parametrizadas en `config.json`):

- **Exclusiones** (se marcan con `excluded_reason`, no se borra nada): máscaras vacías (mezclan
  negativos reales con imágenes sin anotar) e imágenes con una caja anotada de más del 20 % del área.
- **Duplicados:** imágenes con distancia dHash ≤ 6 o con el mismo `cellNN` forman un clúster; se
  conserva una copia por clúster, la de más píxeles anotados.
- **Partición agrupada:** los grupos se forman uniendo duplicados, mismo `cellNN` y mismo UUID (si el
  UUID produce un grupo de más del 35 % de las imágenes se usa solo duplicados y `cellNN`). Los
  grupos completos se asignan 70/15/15 con semilla 42 y el script verifica que ningún grupo quede en
  dos particiones.

Todos los experimentos deben leer `data/processed/splits/*.csv` en lugar de volver a particionar.

## 2. Evaluación común

Todas las métricas de píxel se calculan sobre la clase miotubo, a escala 0.25 y contra las máscaras
PNG originales, con `myotubes.metrics`: PR-AUC, ROC-AUC, IoU, Dice, precisión, recall, recall con
precisión ≥ 0.80 y matriz de confusión. Los umbrales se eligen con entrenamiento (HGB) o con
validación (U-Net y YOLO, indicado donde corresponde), nunca con test.

## 3. Modelos

### Línea base y HGB
Se ejecutan desde `notebooks/02_pipeline_y_linea_base.ipynb`, que guarda sus tablas en `reports/`. El
HGB usa seis características por píxel (intensidad, dos suavizados gaussianos, desviación estándar
local, oscuridad respecto al fondo local y respuesta de Sato), 150 000 píxeles por clase y corre en
CPU.

### YOLO11-seg
```bash
python scripts/train_yolo.py --mode finetune     # todos los parámetros entrenables
python scripts/train_yolo.py --mode transfer     # primeras 10 capas congeladas
python scripts/train_yolo.py --mode finetune --prepare-only   # solo escribe el dataset
```
Genera `runs/yolo/dataset_segment/` y `runs/yolo/training/segment_<modo>/` (50 épocas, 1024 px,
lote 8 por defecto). Para obtener métricas de píxel comparables con el resto:

```bash
python scripts/evaluate_yolo_pixels.py --raw data/raw/vt --splits data/processed/splits \
  --weights runs/yolo/training/segment_finetune/weights/best.pt \
  --output reports/yolo_finetune_pixel_metrics
```

### U-Net
```bash
python scripts/train_unet.py                                   # U-Net + ResNet34 (ImageNet)
python scripts/train_unet.py --epochs 2 --steps-per-epoch 5    # prueba rápida
python scripts/train_unet.py --arch UnetPlusPlus --encoder efficientnet-b2
python scripts/train_unet.py --cldice-weight 0.5               # añade clDice (estructuras tubulares)
python scripts/train_unet.py --eval-only runs/unet/Unet_resnet34/best.pt
```
Entrena con parches de 512 px (60 % centrados en miotubo), BCE con peso positivo 10 más Dice,
AdamW con decaimiento coseno y parada anticipada por PR-AUC de validación. Guarda `best.pt`,
`historial.csv` y las métricas de validación (JSON y CSV) en `runs/unet/<arq>_<encoder>/`. Los
resultados de la corrida de referencia están en `Unet_resnet34/`.

## 4. Evaluación final en test

El conjunto de prueba no se usa durante el desarrollo. Cuando los modelos estén congelados, una
sola ejecución lo evalúa con el mismo protocolo:

```bash
python scripts/evaluate_test.py --raw data/raw/vt --splits data/processed/splits \
  --unet-ckpt Unet_resnet34/best.pt \
  --yolo-weights runs/yolo/training/segment_finetune/weights/best.pt --yolo-map
```
El HGB se reentrena con `splits/train.csv`. Los umbrales se fijan en entrenamiento o validación. El
script se detiene si alguna imagen de test aparece en entrenamiento o validación. Salida en
`reports/test_eval/`: `metricas_test.csv/json`, métricas por imagen, matrices de confusión y
`curvas_test.png`.

## Notas sobre los datos

- Las etiquetas son rectángulos rotados de cuatro vértices sobre tramos de miotubo, no contornos
  completos, y muchos miotubos visibles no están anotados: la máscara es una anotación parcial, de
  modo que los falsos positivos de un modelo pueden ser miotubos reales y las métricas subestiman su
  desempeño.
- 34 máscaras están vacías (algunas con miotubos visibles), hay 2 cajas gigantes erróneas y 30
  polígonos fuera de la imagen.
- Solo el 1.76 % de los píxeles es miotubo (≈ 56:1): se evalúa con IoU/Dice y PR-AUC, no con exactitud.
- Hay 117 pares casi duplicados; una partición aleatoria filtra en promedio 36 % de la validación
  hacia entrenamiento, por lo que siempre se usa la partición agrupada.

## Informe y presentación

- `reports/reporte_latex/`: informe completo en LaTeX. Para Overleaf, comprimir la carpeta y subirla
  como proyecto nuevo (compilar `main.tex`).
- `reports/presentacion/diapositivas.html`: presentación (flechas o clics para avanzar); copiar allí
  las figuras de `reports/reporte_latex/figures/` a una carpeta `figures/` si falta.
- `scripts/report_figures/`: scripts que generan las figuras del informe a partir de las predicciones.

## Reproducibilidad

Semilla fija (`config.json`, `--seed` en los scripts de entrenamiento). Las particiones quedan en
`data/processed/splits/*.csv`; los parámetros de YOLO en los `args.yaml` de cada corrida.
