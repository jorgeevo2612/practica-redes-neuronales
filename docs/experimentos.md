# Experimentos realizados — práctica Redes Neuronales

**Fecha:** 28/11/2026. **Estado:** seis experimentos completados. El conjunto de test de 2.590 ejemplos sigue reservado.

## Protocolo común

Dataset *Airline Passenger Satisfaction*: 25.893 ejemplos limpios, 27 características, clasificación binaria. División estratificada: 20.713 train / 2.590 validación / 2.590 test (semilla 42). Normalización MinMax ajustada solo en train. En todos los experimentos se usa ReLU, Adam, batch 64, máximo 100 épocas, inicialización Glorot por defecto y Early Stopping con paciencia 15, monitorizando val_loss y restaurando los mejores pesos.

**Los resultados reflejan el modelo restaurado por Early Stopping**, no necesariamente el último epoch. Los experimentos se realizaron una sola vez cada uno: diferencias pequeñas no deben interpretarse como evidencia concluyente de superioridad.

## Resultados

| ID | Registro | Capas | LR | Dropout | Train accuracy | Val accuracy | Épocas | Segundos |
|---|---|---|---|---|---|---|---|---|
| E01 | baseline_001 | 64,32 | 0.001 | 0 | 95,34 % | 94,21 % | 40 | 31,33 |
| E02 | arquitectura_002_small | 32,16 | 0.001 | 0 | 95,23 % | 94,09 % | 86 | 53,66 |
| E03 | arquitectura_003_deep | 64,32,16 | 0.001 | 0 | 95,53 % | 94,67 % | 50 | 38,48 |
| E04 | optimizacion_004_lr0005 | 64,32,16 | 0.0005 | 0 | 95,45 % | 93,94 % | 73 | 50,68 |
| E05 | optimizacion_005_lr002 | 64,32,16 | 0.002 | 0 | 95,66 % | 94,86 % | 45 | 34,40 |
| **E06** | **regularizacion_006_dropout01** | **64,32,16** | **0.002** | **0.1** | **95,42 %** | **95,10 %** | **46** | **39,87** |

Los archivos de referencia son **results/records/NOMBRE.json** (métricas y parámetros) y **results/figures/NOMBRE.png** (curvas). Se generaron localmente en WSL y **deben subirse desde ese ordenador**. La tabla global se regenera con `python -m src.collect_results` y no se versiona.

## E01 — Baseline

**Hipótesis:** dos capas ocultas con 64 y 32 neuronas pueden aprender las relaciones no lineales entre variables del vuelo y satisfacción. Red 27 → 64 → 32 → 1, con 3.905 parámetros, Adam LR 0.001.

**Resultado:** 95,34 % train / 94,21 % val, 40 épocas. Val_loss mínimo aproximado de 0,1288 en época 25. Se observa estancamiento de validación mientras sigue mejorando entrenamiento.

**Decisión:** explorar si una red más pequeña conserva el rendimiento.

## E02 — Arquitectura pequeña

**Cambio controlado:** capas 32,16; 1.441 parámetros (aprox. 63 % menos que E01). Resto constante.

**Resultado:** 95,23 % train / 94,09 % val, 86 épocas. Reducción de solo 0,12 puntos en validación, aunque con una val_loss mínima mayor (~0,149).

**Decisión:** probar añadir profundidad.

## E03 — Arquitectura profunda

**Cambio respecto al baseline:** añadir capa oculta de 16 neuronas: 64,32,16 (4.417 parámetros).

**Resultado:** 95,53 % train / 94,67 % val, 50 épocas; val_loss mínima 0,1272 en época 35. Diferencia train/val: aproximadamente 0,86 puntos porcentuales.

**Decisión:** mantener esta red para investigar learning rate.

## E04 — Learning rate 0.0005

**Cambio respecto a E03:** reducir la tasa de Adam de 0.001 a 0.0005.

**Resultado:** 95,45 % train / 93,94 % val, 73 épocas. Val_loss mínima ~0,1383 en época 58.

**Decisión:** en este entrenamiento reducir LR no mejoró; probar una tasa mayor.

## E05 — Learning rate 0.002

**Cambio respecto a E03:** aumentar LR a 0.002, sin regularización.

**Resultado:** 95,66 % train / 94,86 % val, 45 épocas; val_loss mínima ~0,1255 en época 30. Diferencia train/val: ~0,80 puntos.

**Decisión:** emplear E05 como control sin regularización para comparar Dropout y L2.

## E06 — Dropout 0.1 (mejor candidato provisional)

**Cambio respecto a E05:** añadir Dropout 0.1 después de las capas ocultas, manteniendo arquitectura, optimizador y LR.

**Resultado:** **95,42 % train / 95,10 % val**, 46 épocas. Val_loss mínima **0,1216 en la época 31**; la parada ocurre 15 épocas después. El valor final proviene del modelo con pesos restaurados.

**Interpretación:** menor accuracy en entrenamiento (~0,24 puntos menos que E05), mayor en validación (~0,23 puntos más) y brecha train/val de ~0,33 puntos. La mejora observada equivale a unos seis ejemplos más clasificados correctamente en validación; es prometedora, pero conviene verificar estabilidad.

**Decisión:** conservar E06 como candidato. **No se ha seleccionado aún un modelo definitivo ni se ha evaluado test.**

## Próximos experimentos propuestos

### E07 — Regularización L2 frente a E05

Hipótesis: L2 reduce la complejidad efectiva sin desactivar unidades. Para aislar su efecto, no incluir Dropout en la primera comparación.

~~~bash
python -m src.train \
  --name regularizacion_007_l2_0001 \
  --layers 64,32,16 --activation relu \
  --optimizer adam --lr 0.002 --l2 0.0001 \
  --epochs 100 --batch-size 64 --patience 15
~~~

### E08 — Batch Normalization frente a E05

Hipótesis: normalizar las activaciones intermedias cambia la estabilidad/convergencia. Usar control E05, sin Dropout ni L2.

~~~bash
python -m src.train \
  --name normalizacion_008_batchnorm \
  --layers 64,32,16 --activation relu \
  --optimizer adam --lr 0.002 --batch-norm \
  --epochs 100 --batch-size 64 --patience 15
~~~

### Otras comparaciones

- Optimizadores: Adam frente a SGD con Momentum y/o RMSprop, justificando learning rates apropiados.
- Inicialización: Glorot (actual) frente a He para activaciones ReLU.
- Robustez: repetir finalistas con varias **semillas de inicialización manteniendo el split fijo**. Actualmente `--seed` cambia tanto inicialización como partición; **separar ambas semillas antes de repetir**.

## Elección y evaluación final

Seleccionar y documentar el modelo usando **solo validación** (accuracy, loss, brecha train-val, complejidad y estabilidad). Congelar arquitectura/hiperparámetros y guardar el modelo con `--save-model`. **E01–E06 no tienen fichero .keras guardado**. Una vez cerrado el protocolo, evaluar **una sola vez** el conjunto de test y obtener su matriz de confusión para la memoria. No alterar el diseño en función del test.
