# Guion de memoria (requisitos del enunciado)

## 1. Portada
Título, autores y correos, número de grupo, asignatura/titulación y fecha.

## 2. Introducción
Problema de satisfacción, 25.976 observaciones originales, 25.893 limpias, 27 atributos, distribución de clases, limpieza, codificación, outliers, correlaciones y división 80/10/10. Describir la discrepancia 180 vs 30 minutos del notebook oficial.

## 3. Proceso de diseño
Para CADA experimento: hipótesis, arquitectura, activaciones, inicializador, optimizador, learning rate, batch size, épocas, Early Stopping, regularización, parámetros, tiempo y métricas train/validación. Adjuntar gráficas y explicar la siguiente decisión.

## 4. Resultados finales
Características de la red elegida usando solo validación. Curvas de entrenamiento de la red final. **Una única evaluación del test reservado**, accuracy, matriz de confusión e interpretación (filas: reales, columnas: predichas).

## 5. Conclusiones
Síntesis de resultados, diferencias respecto al baseline, posibles limitaciones y mejoras.

## Notas metodológicas
- Error bayesiano de referencia indicado en enunciado: 3%.
- No utilizar test final para modificar arquitectura o hiperparámetros.
- El profesor desaconseja grid search salvo ajuste fino al final.
- Entrega de una sola memoria PDF el viernes 4/12/2026; conservar notebooks fuente.
