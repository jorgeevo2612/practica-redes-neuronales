# Plan de trabajo — grupo de cuatro

**Estado a 28/11/2026:** E01–E06 completados y documentados. Mejor modelo provisional: **E06** con **95,10 % de accuracy en validación**. **Test final reservado**.

**Entrega oficial: 4 de diciembre de 2026**, memoria PDF única en Moodle.

Consultar [docs/experimentos.md](experimentos.md) antes de entrenar, para no duplicar experimentos.

## Reparto propuesto (asignar nombres entre vosotros)

| Responsable | Trabajo a realizar | Entregables |
|---|---|---|
| Integrante A — Datos | EDA, distribuciones, correlaciones, outliers, comparación con preprocesamiento oficial | Notebook/figuras, sección de introducción y datos |
| Integrante B — Regularización | E07 L2 y E08 BatchNorm frente a E05; interpretar loss y curvas | JSON + PNG, justificación en docs/experimentos.md |
| Integrante C — Optimización | SGD+Momentum/RMSprop e inicialización He vs Glorot | JSON + PNG y conclusiones de cada comparación |
| Integrante D — Integración | Consolidar resultados y memoria; repetir finalistas con split fijo; selección consensuada | Tablas, gráficas comparativas, memoria y protocolo final |

**Ya hecho:** E01 (baseline), E02 (menos neuronas), E03 (más profundidad), E04 (LR 0.0005), E05 (LR 0.002) y E06 (Dropout 0.1). No repetirlos por duplicado salvo estudio específico de robustez.

## Calendario interno sugerido

- **29–30 noviembre:** EDA, L2, BatchNorm, comparación de optimizadores e inicialización; subir PR.
- **1 diciembre:** consolidar resultados y comparar finalistas con inicializaciones distintas, manteniendo el mismo split.
- **2 diciembre:** congelar el modelo/protocolo de entrenamiento usando validación; guardar .keras; evaluación única en test.
- **3 diciembre:** terminar y revisar memoria, coherencia numérica y figuras.
- **4 diciembre:** entregar memoria PDF en Moodle.

Son hitos sugeridos, no obligaciones adicionales del profesor.

## Protocolo para cada experimento

1. Formular una hipótesis concreta y elegir el modelo de control.
2. Cambiar preferentemente una sola variable (por ejemplo L2 frente a E05 sin regularización).
3. Mantener el **mismo conjunto de datos y la misma partición**; actualmente se usa semilla 42.
4. Escoger nombre único con `--name`. El script no sobrescribe JSON existentes.
5. Examinar accuracy train/val, loss train/val, épocas y curvas. No usar test.
6. Versionar **results/records/NOMBRE.json** y **results/figures/NOMBRE.png**.
7. Actualizar **docs/experimentos.md** con motivación, parámetros y aprendizaje.
8. Abrir Pull Request y dejar que otro integrante revise antes de fusionar.

**Aviso:** `--seed` controla tanto la división de los datos como la inicialización de TensorFlow. Para medir variabilidad por inicialización con validación fija, primero separar la semilla del split (`42`) de la semilla del modelo. **No cambiar simplemente --seed** y tratar como directamente comparables los experimentos.

## GitHub y archivos

- Cada miembro trabaja en una rama propia (por ejemplo `feature/eda`, `feature/regularizacion`, `feature/optimizadores`, `docs/memoria`).
- Antes de empezar, actualizarse desde `main`; no editar el mismo notebook en paralelo.
- Subir solo código, documentación y resultados individuales JSON/PNG.
- No subir `data/processed/*.csv`, `results/experiments.csv`, modelos `.keras`, cachés ni carpetas de entorno.
- **Los JSON/PNG de E01–E06 se generaron en WSL y deben subirse desde ese ordenador; no están adjuntos a esta actualización documental.**

## Memoria PDF

La memoria debe incluir portada y autores, problema/dataset, limpieza y escalado, arquitecturas e hipótesis, hiperparámetros, resultados de los modelos intermedios con gráficas, análisis de bias/variance usando el error bayesiano de referencia del 3 %, decisión final, curvas, accuracy y matriz de confusión del **test final**, conclusiones.

El test final **solo se evalúa una vez después de decidir la configuración**, con acuerdo del grupo. Ver [estructura](memoria/estructura.md).
