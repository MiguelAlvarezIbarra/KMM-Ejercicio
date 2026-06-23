============================================================
  PROYECTO KNN — Clasificación de Riesgo de Diabetes
  Extracción de Conocimientos en Base de Datos · GIDS602
============================================================

DESCRIPCIÓN
-----------
Este proyecto implementa el algoritmo K-Vecinos más Cercanos
(KNN) desde cero en Python puro, sin librerías externas de
Machine Learning. Clasifica pacientes como "Con Riesgo" o
"Sin Riesgo" de desarrollar diabetes a partir de indicadores
clínicos básicos.

ARCHIVOS DEL PROYECTO
---------------------
  generar_dataset.py  →  Genera el CSV con 150 pacientes
  knn.py              →  Implementación del algoritmo KNN
  main.py             →  Flujo completo (ejecutar este)
  README.txt          →  Este archivo

REQUISITOS
----------
  - Python 3.7 o superior
  - Sin dependencias externas (solo librería estándar)

CÓMO EJECUTAR
-------------
Opción A (todo en un paso):
  python main.py
  * Si no existe el CSV, lo genera automáticamente.

Opción B (paso a paso):
  1. python generar_dataset.py   ← genera dataset_pacientes.csv
  2. python main.py              ← ejecuta la clasificación KNN

SALIDA ESPERADA
---------------
  - Estadísticas del dataset generado
  - Clasificación paso a paso de un paciente nuevo con K=3 y K=5
  - Tabla comparativa de exactitud con K = 1, 3, 5, 7
  - Conclusiones sobre el algoritmo

ESTRUCTURA DEL DATASET
-----------------------
  Columna           | Tipo    | Descripción
  ─────────────────────────────────────────────────────
  id                | entero  | Identificador del paciente
  edad              | entero  | Edad en años (20-80)
  imc               | decimal | Índice de masa corporal (18-45)
  glucosa           | entero  | Glucosa en sangre mg/dL (70-200)
  presion           | entero  | Presión sistólica mmHg (80-180)
  horas_ejercicio   | decimal | Horas de ejercicio por semana (0-14)
  antecedentes      | binario | Familiar con diabetes (0=No, 1=Sí)
  diagnostico       | binario | Clase objetivo (0=Sin Riesgo, 1=Con Riesgo)

============================================================
  Autores: Miguel Ángel Álvarez Ibarra
           Claudio Ángel Huerta Ducoing
           Pedro Uriel Pérez Monzón
============================================================
