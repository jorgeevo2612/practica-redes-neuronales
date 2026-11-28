# Práctica Redes Neuronales — Airline Passenger Satisfaction

**Máster de Inteligencia Artificial (UPM), 2026/27 — Práctica Temas 1 y 2**

Objetivo: diseñar y justificar una red neuronal profunda que prediga satisfacción (1) / no satisfacción (0), siguiendo el enunciado de la asignatura. **Entrega: viernes 4 de diciembre de 2026, memoria PDF en Moodle**. Conservar código y notebooks.

## 1. Instalación desde WSL / Ubuntu

Recomendado: conda y Python 3.10. Alternativa: `python3 -m venv .venv` y activar `.venv/bin/activate`.

```bash
conda create -n rrnn-practica python=3.10 -y
conda activate rrnn-practica
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name rrnn-practica --display-name "Python (rrnn-practica)"
```

Comprobar TensorFlow (la GPU no es imprescindible para el baseline):

```bash
python -c 'import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices("GPU"))'
```

## 2. Preparar datos y ejecutar tests

Desde la **raíz del repositorio**:

```bash
python -m src.prepare_data
python -m pytest -q
```

El archivo original está en `data/raw/SatisfactionRawDataset.csv`. El preprocesamiento genera `data/processed/SatisfactionPreparedCleanAttributes.csv` y `data/processed/SatisfactionBinaryEncodedClasses.csv`.

**Diferencia consciente respecto al notebook de clase:** estos CSV tienen entradas limpiadas y codificadas, pero **sin escalado global**. Al entrenar se divide 80/10/10 de forma estratificada, con semilla fija 42, y `MinMaxScaler` se ajusta solo sobre entrenamiento para evitar leakage. En el notebook original se aplica MinMax antes del split. La limpieza replica los límites **3700 km / 30 min / 30 min** que realmente ejecuta su código; el texto menciona 180 minutos, una discrepancia que documentamos.

## 3. Baseline

```bash
python -m src.train --name baseline --layers 64,32 --optimizer adam --lr 0.001 --epochs 100 --batch-size 64
```

Se generan:

- `results/records/baseline.json`: configuración, métricas train/validación, épocas y tiempo.
- `results/figures/baseline.png`: curvas de pérdida y binary accuracy.

Ejemplo de experimento con regularización:

```bash
python -m src.train --name dropout_01 --layers 64,32 --dropout 0.1 --epochs 100
python -m src.collect_results
```

Cada ejecución necesita un **nombre único**. Los registros individuales JSON minimizan conflictos entre compañeros. `results/experiments.csv` se regenera localmente para comparar modelos y no se versiona.

## 4. Evaluación del test final — solo al acabar

**NO mirar ni calcular resultados de test hasta elegir el modelo con validación y dar por cerrado el diseño.** La práctica penaliza el uso incorrecto de los conjuntos de datos.

Para guardar un modelo candidato, añade `--save-model` al comando de entrenamiento; el fichero `.keras` queda local (no se versiona). Tras aprobar en equipo la arquitectura y sus hiperparámetros, fija un modelo final y ejecuta:

```bash
python -m src.evaluate --model results/models/MODELO_ELEGIDO.keras --seed 42
```

Produce matriz de confusión y métricas del **test final reservado**. La selección ha de ser previa y basada exclusivamente en validación.

## 5. Jupyter y colaboración

```bash
jupyter lab
```

- `notebooks/`: EDA y comparaciones.
- `src/`: preprocesamiento, modelos, entrenamiento y evaluación reutilizables.
- `results/records/`: resultados JSON versionables (uno por experimento).
- `results/figures/`: figuras de entrenamiento versionables.
- `docs/memoria/estructura.md`: guion de memoria conforme al enunciado.
- `docs/plan_de_trabajo.md`: reparto orientativo y protocolo de pruebas.

Flujo de Git: cada integrante usa su rama, hace commits pequeños y abre un Pull Request para integrar en `main`. No editar simultáneamente el mismo `.ipynb`; limpiar las salidas antes de confirmar el notebook si son pesadas.

## Requisitos centrales del profesor

Clasificación binaria con salida `sigmoid`, pérdida `binary_crossentropy`, métrica `binary_accuracy`; particiones 80% train, 10% dev, 10% test; justificar *cada etapa* de diseño con modelos intermedios, hiperparámetros y gráficas; error bayesiano de referencia del 3%; GridSearch no recomendado (solo admisible al final para ajuste fino). Memoria final PDF con portada, introducción, proceso, resultados finales y conclusiones.
