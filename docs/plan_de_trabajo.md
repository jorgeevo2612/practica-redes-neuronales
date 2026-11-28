# Plan de trabajo (4 integrantes)

**Responsabilidades orientativas:**

1. Datos/EDA: revisar notebook oficial, validar limpieza y particiones; introducción.
2. Arquitecturas: definir modelo base, estudiar profundidad/anchura y activaciones.
3. Optimización: learning rate, optimizadores, inicialización, L2/Dropout/BatchNorm.
4. Comparación/memoria: reunir JSON, preparar tablas/gráficas, redactar y revisar.

Las decisiones de selección y test final son grupales.

**Protocolo por experimento:**
- Elegir una hipótesis y cambiar preferentemente una sola variable cada vez.
- Mantener la semilla 42 y las mismas particiones.
- Usar un nombre único en `--name`.
- Subir `results/records/<nombre>.json` y `results/figures/<nombre>.png`.
- Anotar brevemente qué aprendimos del resultado, sin ver `test`.
- Abrir PR a `main`, revisar y fusionar.

**Ramas sugeridas:** `feature/data`, `feature/architectures`, `feature/optimization`, `feature/evaluation`.
