# =============================================================
#  generar_dataset.py
#  Genera un dataset sintético de pacientes con riesgo de
#  diabetes y lo guarda como dataset_pacientes.csv
#
#  Columnas generadas:
#    id            → identificador del paciente
#    edad          → años (20-80)
#    imc           → índice de masa corporal (18.0-45.0)
#    glucosa       → nivel de glucosa en sangre mg/dL (70-200)
#    presion       → presión arterial sistólica mmHg (80-180)
#    horas_ejercicio → horas de ejercicio por semana (0-14)
#    antecedentes  → familiar de primer grado con diabetes (0=No, 1=Sí)
#    diagnostico   → etiqueta de clase (0=Sin Riesgo, 1=Con Riesgo)
# =============================================================

import csv
import random
import math

random.seed(42)   # semilla fija → resultados reproducibles


# ──────────────────────────────────────────────
#  FUNCIÓN: calcular diagnóstico basado en reglas
#  inspiradas en factores clínicos reales
# ──────────────────────────────────────────────

def calcular_diagnostico(edad, imc, glucosa, presion, horas_ejercicio, antecedentes):
    """
    Asigna un puntaje de riesgo y decide si el paciente
    tiene riesgo de diabetes (1) o no (0).
    Basado en umbrales clínicos aproximados.
    """
    puntaje = 0

    # Factores de riesgo por edad
    if edad >= 45:
        puntaje += 1
    if edad >= 60:
        puntaje += 1

    # IMC (sobrepeso/obesidad)
    if imc >= 25:
        puntaje += 1
    if imc >= 30:
        puntaje += 1

    # Glucosa elevada (prediabetes ≥ 100, diabetes ≥ 126)
    if glucosa >= 100:
        puntaje += 1
    if glucosa >= 126:
        puntaje += 2

    # Presión arterial alta
    if presion >= 130:
        puntaje += 1

    # Sedentarismo
    if horas_ejercicio < 2:
        puntaje += 1

    # Antecedentes familiares
    if antecedentes == 1:
        puntaje += 2

    # Ruido aleatorio (realismo)
    puntaje += random.randint(-1, 1)

    return 1 if puntaje >= 5 else 0


# ──────────────────────────────────────────────
#  GENERACIÓN DE REGISTROS
# ──────────────────────────────────────────────

def generar_dataset(n=3000):
    registros = []
    for i in range(1, n + 1):
        edad              = random.randint(20, 80)
        imc               = round(random.uniform(18.0, 45.0), 1)
        glucosa           = random.randint(70, 200)
        presion           = random.randint(80, 180)
        horas_ejercicio   = round(random.uniform(0, 14), 1)
        antecedentes      = random.randint(0, 1)
        diagnostico       = calcular_diagnostico(
                                edad, imc, glucosa, presion,
                                horas_ejercicio, antecedentes)
        registros.append({
            "id":              i,
            "edad":            edad,
            "imc":             imc,
            "glucosa":         glucosa,
            "presion":         presion,
            "horas_ejercicio": horas_ejercicio,
            "antecedentes":    antecedentes,
            "diagnostico":     diagnostico,
        })
    return registros


# ──────────────────────────────────────────────
#  GUARDAR CSV
# ──────────────────────────────────────────────

def guardar_csv(registros, nombre_archivo="dataset_pacientes.csv"):
    campos = ["id", "edad", "imc", "glucosa", "presion",
              "horas_ejercicio", "antecedentes", "diagnostico"]
    with open(nombre_archivo, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(registros)
    print(f"[OK] Dataset guardado: {nombre_archivo}  ({len(registros)} registros)")


# ──────────────────────────────────────────────
#  ESTADÍSTICAS BÁSICAS DEL DATASET
# ──────────────────────────────────────────────

def mostrar_estadisticas(registros):
    total   = len(registros)
    riesgo  = sum(1 for r in registros if r["diagnostico"] == 1)
    sin     = total - riesgo

    print("\n  Distribución de clases:")
    print(f"    Con Riesgo  (1): {riesgo:>4} pacientes  ({riesgo/total*100:.1f}%)")
    print(f"    Sin Riesgo  (0): {sin:>4} pacientes  ({sin/total*100:.1f}%)")

    campos_numericos = ["edad", "imc", "glucosa", "presion", "horas_ejercicio"]
    print("\n  Resumen estadístico:")
    print(f"  {'Campo':<20} {'Min':>6} {'Max':>6} {'Promedio':>10}")
    print("  " + "─" * 45)
    for campo in campos_numericos:
        valores = [r[campo] for r in registros]
        print(f"  {campo:<20} {min(valores):>6.1f} {max(valores):>6.1f} "
              f"{sum(valores)/len(valores):>10.2f}")


# ──────────────────────────────────────────────
#  PUNTO DE ENTRADA
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  GENERADOR DE DATASET — Riesgo de Diabetes")
    print("=" * 50)

    registros = generar_dataset(n=150)
    guardar_csv(registros)
    mostrar_estadisticas(registros)

    print("\n[LISTO] Ejecuta main.py para clasificar con KNN.")
    print("=" * 50)
