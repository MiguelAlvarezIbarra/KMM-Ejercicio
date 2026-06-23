# =============================================================
#  knn.py
#  Implementación del algoritmo K-Vecinos más Cercanos (KNN)
#  desde cero, sin librerías externas de Machine Learning.
#
#  Incluye:
#    - Normalización Min-Max de características
#    - Cálculo de distancia euclidiana
#    - Clasificación por votación mayoritaria
#    - Evaluación con métricas de exactitud
# =============================================================

import math
import csv


# ──────────────────────────────────────────────
#  CARGA DEL DATASET
# ──────────────────────────────────────────────

def cargar_dataset(ruta="dataset_pacientes.csv"):
    """
    Lee el archivo CSV y devuelve una lista de diccionarios.
    Convierte todos los valores numéricos al tipo correcto.
    """
    datos = []
    with open(ruta, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for fila in reader:
            datos.append({
                "id":              int(fila["id"]),
                "edad":            int(fila["edad"]),
                "imc":             float(fila["imc"]),
                "glucosa":         int(fila["glucosa"]),
                "presion":         int(fila["presion"]),
                "horas_ejercicio": float(fila["horas_ejercicio"]),
                "antecedentes":    int(fila["antecedentes"]),
                "diagnostico":     int(fila["diagnostico"]),
            })
    return datos


# ──────────────────────────────────────────────
#  NORMALIZACIÓN Min-Max
# ──────────────────────────────────────────────
#  Transforma cada característica al rango [0, 1]
#  para que ninguna variable domine el cálculo de
#  distancia por tener una escala mayor.
#
#  Fórmula:  x_norm = (x - x_min) / (x_max - x_min)

CARACTERISTICAS = ["edad", "imc", "glucosa", "presion",
                   "horas_ejercicio", "antecedentes"]

def calcular_minmax(datos):
    """
    Calcula el mínimo y máximo de cada característica
    usando SOLO el conjunto de entrenamiento.
    Devuelve un diccionario {campo: (min, max)}.
    """
    minmax = {}
    for campo in CARACTERISTICAS:
        valores = [r[campo] for r in datos]
        minmax[campo] = (min(valores), max(valores))
    return minmax


def normalizar(registro, minmax):
    """
    Normaliza un registro usando los valores min/max
    previamente calculados del conjunto de entrenamiento.
    Devuelve una tupla de valores normalizados.
    """
    vector = []
    for campo in CARACTERISTICAS:
        valor     = registro[campo]
        vmin, vmax = minmax[campo]
        if vmax == vmin:          # evitar división por cero
            vector.append(0.0)
        else:
            vector.append((valor - vmin) / (vmax - vmin))
    return tuple(vector)


# ──────────────────────────────────────────────
#  DISTANCIA EUCLIDIANA
# ──────────────────────────────────────────────
#
#  d(p, q) = √( Σ (p_i - q_i)² )
#
#  Trabajamos con vectores normalizados para que
#  todas las características tengan el mismo peso.

def distancia_euclidiana(v1, v2):
    """
    Calcula la distancia euclidiana entre dos vectores.
    Ambos deben tener la misma longitud.
    """
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))


# ──────────────────────────────────────────────
#  CLASIFICACIÓN KNN
# ──────────────────────────────────────────────

def knn_predecir(entrenamiento, minmax, nuevo_registro, k):
    """
    Clasifica un nuevo registro usando KNN.

    Pasos:
      1. Normalizar el nuevo registro.
      2. Calcular la distancia a cada punto de entrenamiento.
      3. Ordenar por distancia y seleccionar los K más cercanos.
      4. Votación mayoritaria entre los K vecinos.

    Parámetros:
      entrenamiento    → lista de registros de entrenamiento
      minmax           → diccionario con min/max por campo
      nuevo_registro   → diccionario con las características del nuevo paciente
      k                → número de vecinos a considerar

    Retorna:
      clase_predicha   → 0 (Sin Riesgo) o 1 (Con Riesgo)
      vecinos          → lista de los K vecinos más cercanos
      distancias       → lista completa de distancias ordenadas
      votos            → conteo de votos por clase
    """
    vector_nuevo = normalizar(nuevo_registro, minmax)

    # ── PASO 1 y 2: Calcular todas las distancias ──
    distancias = []
    for paciente in entrenamiento:
        vector_paciente = normalizar(paciente, minmax)
        d = distancia_euclidiana(vector_nuevo, vector_paciente)
        distancias.append({
            "id":          paciente["id"],
            "distancia":   d,
            "diagnostico": paciente["diagnostico"],
            "edad":        paciente["edad"],
            "imc":         paciente["imc"],
            "glucosa":     paciente["glucosa"],
        })

    # ── PASO 3: Ordenar y seleccionar K vecinos ──
    distancias.sort(key=lambda x: x["distancia"])
    vecinos = distancias[:k]

    # ── PASO 4: Votación mayoritaria ──
    votos = {}
    for vecino in vecinos:
        clase = vecino["diagnostico"]
        votos[clase] = votos.get(clase, 0) + 1

    clase_predicha = max(votos, key=votos.get)

    return clase_predicha, vecinos, distancias, votos


# ──────────────────────────────────────────────
#  DIVISIÓN ENTRENAMIENTO / PRUEBA
# ──────────────────────────────────────────────

def dividir_dataset(datos, proporcion_prueba=0.2, semilla=42):
    """
    Divide el dataset en conjunto de entrenamiento (80%)
    y conjunto de prueba (20%) de forma determinista.
    """
    # Mezcla determinista usando índices
    indices = list(range(len(datos)))
    # Fisher-Yates shuffle manual con semilla
    import random as _rnd
    _rnd.seed(semilla)
    _rnd.shuffle(indices)

    corte = int(len(datos) * proporcion_prueba)
    idx_prueba = set(indices[:corte])

    prueba       = [datos[i] for i in range(len(datos)) if i in idx_prueba]
    entrenamiento = [datos[i] for i in range(len(datos)) if i not in idx_prueba]

    return entrenamiento, prueba


# ──────────────────────────────────────────────
#  EVALUACIÓN DEL MODELO
# ──────────────────────────────────────────────

def evaluar_modelo(entrenamiento, prueba, minmax, k):
    """
    Clasifica todos los registros del conjunto de prueba
    y calcula métricas básicas:
      - Exactitud (accuracy)
      - Verdaderos Positivos / Negativos
      - Falsos Positivos / Negativos
    """
    tp = tn = fp = fn = 0

    for paciente in prueba:
        real, _, _, _ = knn_predecir(entrenamiento, minmax, paciente, k)
        esperado       = paciente["diagnostico"]

        if real == 1 and esperado == 1:
            tp += 1
        elif real == 0 and esperado == 0:
            tn += 1
        elif real == 1 and esperado == 0:
            fp += 1
        else:
            fn += 1

    total    = len(prueba)
    exactitud = (tp + tn) / total * 100 if total > 0 else 0

    return {
        "exactitud": exactitud,
        "tp": tp, "tn": tn,
        "fp": fp, "fn": fn,
        "total": total,
    }
