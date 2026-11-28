# Práctica de Redes Neuronales — Airline Passenger Satisfaction

**Máster de Inteligencia Artificial (UPM), 2026/27 · Temas 1 y 2**  
**Entrega: viernes 4 de diciembre de 2026 · Memoria PDF en Moodle**

> **Estado del equipo — 28/11/2026:** proyecto y preprocesamiento operativos, 3 pruebas de datos superadas y **6 experimentos completados**. Mejor candidato provisional: **E06, 95,10 % de accuracy de validación**. **El test final NO se ha evaluado.**

**Para continuar:** ver [registro de experimentos y próximos comandos](docs/experimentos.md) y [reparto de trabajo y calendario](docs/plan_de_trabajo.md).

## Objetivo y datos

Clasificación binaria de satisfacción de pasajeros: 0 = neutral/insatisfecho; 1 = satisfecho. Dataset original de 25.976 observaciones; limpio: **25.893** registros con **27 características** y clases 0: 14.528 / 1: 11.365.

Particiones estratificadas **80/10/10**: entrenamiento **20.713**, validación **2.590** y test **2.590** (reservado). Semilla inicial 42. Red feedforward con salida sigmoid, pérdida binary_crossentropy y métrica binary_accuracy. Error bayesiano de referencia indicado por el profesor: 3 %.

**Preprocesamiento:** se eliminan registros incompletos/identificadores, se transforman categorías con one-hot y se recortan valores atípicos (distancia a 3.700; retrasos a 30 minutos, tal como hace el código del notebook de clase, aunque su texto menciona 180). El **MinMaxScaler se ajusta solo al conjunto de entrenamiento**, después de dividir los datos, para evitar leakage.

## Resultados de experimentos (E01–E06)

Todos se realizaron con ReLU, Adam, batch 64, máximo 100 épocas, paciencia 15 y semilla 42. Las métricas se obtuvieron **después de restaurar los pesos con menor val_loss** mediante Early Stopping.

| ID | Cambio | Capas ocultas | LR | Dropout | Train accuracy | Val accuracy | Épocas |
|---|---|---|---|---|---|---|---|
| E01 | Baseline | 64,32 | 0.001 | 0 | 95,34 % | 94,21 % | 40 |
| E02 | Red más pequeña | 32,16 | 0.001 | 0 | 95,23 % | 94,09 % | 86 |
| E03 | Añadir profundidad | 64,32,16 | 0.001 | 0 | 95,53 % | 94,67 % | 50 |
| E04 | Bajar LR | 64,32,16 | 0.0005 | 0 | 95,45 % | 93,94 % | 73 |
| E05 | Subir LR | 64,32,16 | 0.002 | 0 | 95,66 % | 94,86 % | 45 |
| **E06** | **Dropout 0.1** | **64,32,16** | **0.002** | **0.1** | **95,42 %** | **95,10 %** | **46** |

**Conclusión provisional:** aumentar profundidad ayudó respecto al baseline; reducir LR no mejoró; aumentarlo a 0.002 mejoró ligeramente; añadir Dropout 0.1 aumentó validación y redujo la brecha train-val a ≈0,33 puntos. Las diferencias pequeñas **no son concluyentes con una sola ejecución**. Más detalles en [docs/experimentos.md](docs/experimentos.md).

## Instalación (WSL / Ubuntu, Python 3.10)

Desde la carpeta del repositorio:

~~~bash
conda create -n rrnn-practica python=3.10 -y
conda activate rrnn-practica
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name rrnn-practica --display-name "Python (rrnn-practica)"
~~~

La GPU **no es imprescindible**. Con NVIDIA en WSL2 se puede instalar opcionalmente:

~~~bash
python -m pip install 'tensorflow[and-cuda]==2.21.0'
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
~~~

En el entorno donde se entrenaron E03–E06 fue necesario añadir al LD_LIBRARY_PATH los directorios nvidia/*/lib dentro de site-packages y /usr/lib/wsl/lib. En WSL2 el controlador de GPU procede de Windows: no instalar un controlador gráfico NVIDIA Linux dentro de WSL.

## Preparación de datos y tests

**Desde la raíz del proyecto:**

~~~bash
python -m src.prepare_data
python -m pytest -q
~~~

El fichero original versionado está en **data/raw/SatisfactionRawDataset.csv**. Los CSV preparados se generan localmente en **data/processed/** y están ignorados por Git. En el entorno probado pasan 3 tests.

## Entrenar un experimento nuevo

Comando para reproducir la configuración E06 con un **nombre distinto**; los experimentos ya registrados no se sobrescriben:

~~~bash
python -m src.train \
  --name repro_e06_integrante \
  --layers 64,32,16 \
  --activation relu \
  --optimizer adam \
  --lr 0.002 \
  --dropout 0.1 \
  --epochs 100 \
  --batch-size 64 \
  --patience 15 \
  --seed 42

python -m src.collect_results
~~~

Se generan **results/records/NOMBRE.json** (parámetros y métricas) y **results/figures/NOMBRE.png** (curvas). **Subir ambos a GitHub** en la rama propia. La tabla global **results/experiments.csv** se regenera y no se versiona.

**Importante:** por ahora, --seed controla **a la vez la inicialización de la red y la partición de datos**. Para comparar inicializaciones con la misma validación, separar las semillas del split (42) y del modelo antes de realizar ese análisis.

## Pendiente antes de la entrega

EDA y redacción de la introducción; regularización L2, Batch Normalization, inicialización He/Glorot, optimizadores alternativos (SGD+Momentum/RMSprop), comparación robusta de finalistas, elección definitiva del modelo y memoria. Reparto sugerido: [plan de trabajo](docs/plan_de_trabajo.md).

Los modelos E01–E06 **no se guardaron como .keras**. Cuando el grupo elija y congele su configuración definitiva, se entrenará/guardará el modelo con --save-model. **Solo entonces** se ejecutará una vez:

~~~bash
python -m src.evaluate --model results/models/MODELO_ELEGIDO.keras --seed 42
~~~

**No ejecutar antes:** utilizar el test para decidir hiperparámetros invalida la metodología de la práctica.

## Organización y colaboración

- **src/**: datos, modelos, entrenamiento, informes y evaluación final.
- **notebooks/**: exploración y comparaciones; evitar editar el mismo notebook en paralelo.
- **results/records/** y **results/figures/**: JSON y PNG de cada experimento (**versionables**).
- **docs/experimentos.md**: decisiones e hipótesis; **docs/plan_de_trabajo.md**: tareas.
- **docs/memoria/estructura.md**: requisitos de la memoria.

Usar ramas independientes y Pull Requests a main; nombres únicos de experimentos. **No subir** CSV preparados, results/experiments.csv, modelos .keras, cachés ni entornos/credenciales. El grupo debe seleccionar conjuntamente el modelo y reservar el test final.
