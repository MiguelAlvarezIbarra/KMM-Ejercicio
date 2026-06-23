# =============================================================
#  main.py
#  Punto de entrada principal del proyecto KNN.
#
#  Flujo completo:
#    1. Genera el dataset (si no existe)
#    2. Carga los datos desde CSV
#    3. Divide en entrenamiento / prueba
#    4. Normaliza los datos
#    5. Clasifica un paciente nuevo paso a paso
#    6. Evalúa el modelo con K = 3, 5 y 7
#    7. Muestra conclusiones
#
#  EJECUCIÓN:
#    python main.py
# =============================================================

import os
from generar_dataset import generar_dataset, guardar_csv
from knn import (cargar_dataset, calcular_minmax, normalizar,
                 knn_predecir, dividir_dataset, evaluar_modelo,
                 CARACTERISTICAS)


# ─────────────────────────────────────────────
#  UTILIDADES DE PRESENTACIÓN
# ─────────────────────────────────────────────

def separador(caracter="═", ancho=65):
    print(caracter * ancho)

def titulo(texto):
    separador()
    print(f"  {texto}")
    separador()

def subtitulo(texto):
    largo = 60 - len(texto)
    print(f"\n── {texto} {'─' * max(0, largo)}")


# ─────────────────────────────────────────────
#  ETIQUETAS LEGIBLES
# ─────────────────────────────────────────────

ETIQUETA = {0: "SIN RIESGO", 1: "CON RIESGO"}

NOMBRE_CAMPO = {
    "edad":            "Edad (años)",
    "imc":             "IMC",
    "glucosa":         "Glucosa (mg/dL)",
    "presion":         "Presión arterial (mmHg)",
    "horas_ejercicio": "Horas ejercicio/semana",
    "antecedentes":    "Antecedentes familiares",
}


# ─────────────────────────────────────────────
#  PASO A PASO: Clasificar un paciente nuevo
# ─────────────────────────────────────────────

def mostrar_clasificacion(entrenamiento, minmax, paciente_nuevo, k):

    titulo(f"CLASIFICACIÓN PASO A PASO  (K = {k})")

    # ── Datos del nuevo paciente ──
    subtitulo("NUEVO PACIENTE A CLASIFICAR")
    print()
    for campo in CARACTERISTICAS:
        val = paciente_nuevo[campo]
        label = NOMBRE_CAMPO[campo]
        extra = ""
        if campo == "antecedentes":
            extra = "  → Sí" if val == 1 else "  → No"
        print(f"    {label:<30}: {val}{extra}")
    print(f"\n    Diagnóstico esperado         : ???  (KNN lo determinará)")

    # ── Normalización ──
    subtitulo("PASO 1 — Normalización Min-Max de los datos")
    print(f"\n  {'Campo':<30} {'Val. original':>14} {'Val. normalizado':>16}")
    print("  " + "─" * 62)
    vector_nuevo = normalizar(paciente_nuevo, minmax)
    for campo, val_norm in zip(CARACTERISTICAS, vector_nuevo):
        val_orig = paciente_nuevo[campo]
        vmin, vmax = minmax[campo]
        print(f"  {NOMBRE_CAMPO[campo]:<30} {str(val_orig):>14} {val_norm:>16.4f}")

    # ── Clasificar y obtener vecinos ──
    clase, vecinos, todas_dist, votos = knn_predecir(
        entrenamiento, minmax, paciente_nuevo, k)

    # ── Distancias (top 10) ──
    subtitulo("PASO 2 — Cálculo de distancias euclidianas (Top 10)")
    print(f"\n  {'#':>3}  {'ID':>4}  {'Edad':>5}  {'IMC':>5}  {'Glucosa':>8}  "
          f"{'Dist.':>8}  {'Diagnóstico'}")
    print("  " + "─" * 58)
    for i, d in enumerate(todas_dist[:10], 1):
        marcador = " ◄ vecino" if i <= k else ""
        clase_str = ETIQUETA[d["diagnostico"]]
        print(f"  {i:>3}  {d['id']:>4}  {d['edad']:>5}  {d['imc']:>5.1f}  "
              f"{d['glucosa']:>8}  {d['distancia']:>8.4f}  {clase_str}{marcador}")

    # ── K vecinos seleccionados ──
    subtitulo(f"PASO 3 — Los {k} vecinos más cercanos seleccionados")
    print(f"\n  {'ID':>4}  {'Edad':>5}  {'IMC':>5}  {'Glucosa':>8}  "
          f"{'Distancia':>10}  {'Diagnóstico'}")
    print("  " + "─" * 58)
    for v in vecinos:
        clase_str = ETIQUETA[v["diagnostico"]]
        print(f"  {v['id']:>4}  {v['edad']:>5}  {v['imc']:>5.1f}  "
              f"{v['glucosa']:>8}  {v['distancia']:>10.4f}  {clase_str}")

    # ── Votación ──
    subtitulo("PASO 4 — Votación mayoritaria")
    print()
    for c, n in sorted(votos.items()):
        barra = "█" * n
        print(f"    {ETIQUETA[c]:<12}  {barra}  ({n} voto{'s' if n > 1 else ''})")

    # ── Resultado ──
    separador("─")
    print(f"\n  RESULTADO con K = {k}:")
    print(f"\n    El paciente se clasifica como →  [ {ETIQUETA[clase]} ]\n")
    separador("─")

    return clase


# ─────────────────────────────────────────────
#  EVALUACIÓN CON MÚLTIPLES K
# ─────────────────────────────────────────────

def mostrar_evaluacion(entrenamiento, prueba, minmax):
    titulo("EVALUACIÓN DEL MODELO — Comparación de K")

    print(f"\n  {'K':>3}  {'Exactitud':>10}  {'TP':>4}  {'TN':>4}  "
          f"{'FP':>4}  {'FN':>4}  {'Total prueba':>13}")
    print("  " + "─" * 53)

    for k in [1, 3, 5, 7]:
        m = evaluar_modelo(entrenamiento, prueba, minmax, k)
        print(f"  {k:>3}  {m['exactitud']:>9.1f}%  {m['tp']:>4}  {m['tn']:>4}  "
              f"{m['fp']:>4}  {m['fn']:>4}  {m['total']:>13}")

    print()
    print("  TP = Verdadero Positivo  (Con Riesgo predicho correctamente)")
    print("  TN = Verdadero Negativo  (Sin Riesgo predicho correctamente)")
    print("  FP = Falso Positivo      (Sin Riesgo clasificado como Con Riesgo)")
    print("  FN = Falso Negativo      (Con Riesgo clasificado como Sin Riesgo)")


# ─────────────────────────────────────────────
#  PUNTO DE ENTRADA PRINCIPAL
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── 1. Generar CSV si no existe ──
    RUTA_CSV = "dataset_pacientes.csv"
    if not os.path.exists(RUTA_CSV):
        print("[INFO] Dataset no encontrado. Generando...")
        registros = generar_dataset(n=150)
        guardar_csv(registros, RUTA_CSV)
    else:
        print(f"[INFO] Dataset encontrado: {RUTA_CSV}")

    # ── 2. Cargar datos ──
    datos = cargar_dataset(RUTA_CSV)
    print(f"[INFO] {len(datos)} registros cargados.")

    # ── 3. Dividir: 80% entrenamiento, 20% prueba ──
    entrenamiento, prueba = dividir_dataset(datos, proporcion_prueba=0.20)
    print(f"[INFO] Entrenamiento: {len(entrenamiento)}  |  Prueba: {len(prueba)}")

    # ── 4. Calcular parámetros de normalización ──
    minmax = calcular_minmax(entrenamiento)

    print()

    # ── 5. Clasificar un paciente nuevo (ejemplo del ejercicio) ──
    paciente_nuevo = {
        "edad":            52,
        "imc":             31.4,
        "glucosa":         118,
        "presion":         135,
        "horas_ejercicio": 1.5,
        "antecedentes":    1,
    }

    mostrar_clasificacion(entrenamiento, minmax, paciente_nuevo, k=3)
    print("\n")
    mostrar_clasificacion(entrenamiento, minmax, paciente_nuevo, k=5)

    # ── 6. Evaluar el modelo con distintos K ──
    print("\n")
    mostrar_evaluacion(entrenamiento, prueba, minmax)

    # ── 7. Conclusión ──
    titulo("CONCLUSIONES")
    print("""
  1. La normalización Min-Max es ESENCIAL en KNN. Sin ella, variables
     como 'glucosa' (70-200) dominarían sobre 'antecedentes' (0 o 1),
     distorsionando completamente las distancias calculadas.

  2. El valor de K impacta directamente en el resultado:
     • K muy pequeño (K=1): sensible al ruido, puede sobreajustar.
     • K muy grande: pierde precisión al incluir vecinos lejanos.
     • K=3 o K=5 suelen ofrecer buen equilibrio en datasets medianos.

  3. KNN es un algoritmo de aprendizaje "perezoso" (lazy learning):
     no construye un modelo durante el entrenamiento, sino que
     calcula distancias en tiempo real al clasificar cada consulta.

  4. En este dataset médico, los Falsos Negativos (FN) son más
     peligrosos que los FP, ya que implican no detectar un paciente
     en riesgo real de diabetes.
    """)
    separador()
    print("  Proyecto KNN — Ejercicio Práctico  |  GIDS602")
    separador()
