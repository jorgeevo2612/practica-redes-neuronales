# Predicción de la satisfacción de pasajeros de aerolíneas

## Entorno del notebook de entrenamiento

Crea el entorno Conda `ann-and-rl` con Miniconda desde WSL2. Usa Python 3.12, TensorFlow 2.17.1 y Keras 3.6.0.

```bash
conda create -n ann-and-rl --override-channels -c conda-forge python=3.12 pip
conda activate ann-and-rl

python -m pip install \
  "tensorflow[and-cuda]==2.17.1" "keras==3.6.0" \
  "numpy==1.26.4" "pandas>=2.2,<3" \
  scikit-learn matplotlib seaborn bokeh tqdm ipykernel

python -m pip check
```

Abre la raíz del repositorio en VS Code conectado a WSL. Con las extensiones **Python** y **Jupyter**, elige **Select Kernel → Python Environments → ann-and-rl**. Puedes comprobar el acceso a la GPU con `nvidia-smi` en WSL. Los resultados guardados se verificaron en CPU. [Kernels en VS Code](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

## Trabajo realizado

- [Preparación de datos](PreparingSatisfactionDataset.ipynb). Genera los CSV de [atributos y etiquetas](data/) con 25.893 pasajeros, 27 atributos y una etiqueta binaria de satisfacción.
- [Entrenamiento y evaluación](TrainingSatisfactionModel.ipynb). Compara 17 experimentos de arquitectura, activación, optimización, inicialización y regularización con una partición fija 80/10/10. Incluye las curvas, la tabla comparativa y la matriz de confusión final.

El modelo elegido usa cuatro capas ocultas ReLU de `40 → 40 → 40 → 20`, salida sigmoide, SGD con tasa `0.05`, Dropout de `0.2` y parada temprana. Obtuvo **95,98 % de acierto en desarrollo** y **94,86 % en prueba final** (133 errores de 2.590).
