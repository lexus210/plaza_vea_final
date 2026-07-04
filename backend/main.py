from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pandas as pd
import numpy as np
import joblib
import json
import os

# ==========================================================
# CONFIGURACIÓN
# ==========================================================

app = FastAPI(
    title="Predicciones Plaza Vea El Tambo",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================================
# CARGA DE MODELOS
# ==========================================================

MODEL_DIR = "models"

lr = joblib.load(os.path.join(MODEL_DIR, "regresion_lineal.pkl"))
rf = joblib.load(os.path.join(MODEL_DIR, "random_forest.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

with open(os.path.join(MODEL_DIR, "metadata.json"), encoding="utf-8") as f:
    metadata = json.load(f)

FEATURES = metadata["features"]
CATEGORIAS = metadata["categorias"]

print("Modelos cargados correctamente")
print("Categorías:", CATEGORIAS)
print("Features:", FEATURES)

# ==========================================================
# MODELO DE ENTRADA
# ==========================================================

class InputData(BaseModel):
    precio: float
    promocion: int
    mes: int
    dia: int
    categoria: str

class ChatRequest(BaseModel):
    pregunta: str

# ==========================================================
# FUNCIÓN PARA ARMAR EL DATAFRAME
# ==========================================================

def construir_dataframe(data: InputData):

    fila = {}

    for feature in FEATURES:
        fila[feature] = 0

    # Variables numéricas
    if "Precio_Unitario" in fila:
        fila["Precio_Unitario"] = data.precio

    if "Promocion" in fila:
        fila["Promocion"] = data.promocion

    if "Mes_Num" in fila:
        fila["Mes_Num"] = data.mes

    if "Dia_Num" in fila:
        fila["Dia_Num"] = data.dia

    # Variables OneHot
    categoria_col = f"Cat_{data.categoria}"

    if categoria_col in fila:
        fila[categoria_col] = 1

    X = pd.DataFrame([fila])

    return X

# ==========================================================
# GENERAR INSIGHT
# ==========================================================

def generar_insight(data: InputData, pred):

    texto = []

    if data.promocion == 1:
        texto.append(
            "La promoción aplicada incrementa la probabilidad de obtener mayores ventas."
        )
    else:
        texto.append(
            "No existe promoción activa, por lo que las ventas dependerán principalmente del precio y del comportamiento histórico."
        )

    if data.precio < 15:
        texto.append(
            "El precio es relativamente bajo, lo que suele favorecer el volumen de ventas."
        )

    elif data.precio > 50:
        texto.append(
            "El precio es elevado; podría reducir la demanda dependiendo de la categoría."
        )

    else:
        texto.append(
            "El precio se encuentra dentro de un rango comercial habitual."
        )

    if pred > 80:
        texto.append(
            "El modelo estima un escenario de alta demanda."
        )

    elif pred > 40:
        texto.append(
            "Se espera una demanda media."
        )

    else:
        texto.append(
            "La demanda esperada es relativamente baja."
        )

    return " ".join(texto)

# ==========================================================
# RECOMENDACIÓN GERENCIAL
# ==========================================================

def generar_recomendacion(pred):

    if pred >= 80:
        return (
            "Se recomienda incrementar el stock disponible para evitar quiebres de inventario."
        )

    if pred >= 40:
        return (
            "Mantener el nivel actual de inventario y monitorear el comportamiento diario."
        )

    return (
        "No es necesario incrementar el stock; puede evaluarse una campaña promocional."
    )
    
# ==========================================================
# ENDPOINT DE PREDICCIÓN
# ==========================================================

@app.post("/predict")
def predict(data: InputData):

    try:

        # Construir DataFrame exactamente igual al entrenamiento
        X = construir_dataframe(data)

        # Escalar únicamente para Regresión Lineal
        X_scaled = scaler.transform(X)

        # Predicciones
        pred_lr = float(lr.predict(X_scaled)[0])
        pred_rf = float(rf.predict(X)[0])

        mejor_modelo = (
            "Random Forest"
            if pred_rf >= pred_lr
            else "Regresión Lineal"
        )

        mejor_pred = max(pred_lr, pred_rf)

        return {
            "regresion_lineal": round(pred_lr, 2),
            "random_forest": round(pred_rf, 2),
            "mejor_modelo": mejor_modelo,
            "prediccion_final": round(mejor_pred, 2),
            "insight": generar_insight(data, mejor_pred),
            "recomendacion": generar_recomendacion(mejor_pred)
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ==========================================================
# CHATBOT
# ==========================================================

@app.post("/chat")
def chat(req: ChatRequest):

    pregunta = req.pregunta.lower()

    # ------------------------------------------------------
    # Sistema
    # ------------------------------------------------------

    if any(x in pregunta for x in [
        "sirve",
        "sistema",
        "objetivo",
        "hace",
        "funciona"
    ]):

        return {
            "respuesta":
            "Este sistema ayuda a estimar la cantidad de ventas esperadas utilizando modelos de Machine Learning entrenados con datos históricos de Plaza Vea El Tambo. Su propósito es apoyar la toma de decisiones sobre inventario, promociones y planificación comercial."
        }

    # ------------------------------------------------------
    # Precio
    # ------------------------------------------------------

    if "precio" in pregunta:

        return {
            "respuesta":
            "El precio representa el valor de venta del producto. El modelo analiza cómo distintos precios afectan el comportamiento histórico de las ventas. Un precio menor suele incrementar el volumen vendido, mientras que un precio alto puede reducir la demanda."
        }

    # ------------------------------------------------------
    # Promoción
    # ------------------------------------------------------

    if "promocion" in pregunta or "promoción" in pregunta:

        return {
            "respuesta":
            "La promoción indica únicamente si existió una promoción (Sí o No). El modelo no diferencia entre descuentos, 2x1 o cupones; solamente aprende si la existencia de una promoción incrementó las ventas."
        }

    # ------------------------------------------------------
    # Mes
    # ------------------------------------------------------

    if "mes" in pregunta:

        return {
            "respuesta":
            "El mes permite capturar la estacionalidad de las ventas. Algunos meses presentan mayor demanda debido a campañas comerciales, vacaciones, fiestas o comportamiento histórico del consumidor."
        }

    # ------------------------------------------------------
    # Día
    # ------------------------------------------------------

    if "dia" in pregunta or "día" in pregunta:

        return {
            "respuesta":
            "El día representa el día de la semana (1=Lunes ... 7=Domingo). Esto permite identificar patrones como mayores ventas durante fines de semana o determinados días laborales."
        }

    # ------------------------------------------------------
    # Categoría
    # ------------------------------------------------------

    if "categoria" in pregunta or "categoría" in pregunta:

        return {
            "respuesta":
            "Cada categoría de productos posee un comportamiento distinto. Por ejemplo, Carnes, Lácteos y Bebidas presentan patrones históricos de venta diferentes, por lo que el modelo considera esta información."
        }

    # ------------------------------------------------------
    # Regresión Lineal
    # ------------------------------------------------------

    if "regresion" in pregunta or "lineal" in pregunta:

        return {
            "respuesta":
            "La Regresión Lineal estima las ventas mediante relaciones lineales entre las variables. Es un modelo sencillo, rápido y fácilmente interpretable."
        }

    # ------------------------------------------------------
    # Random Forest
    # ------------------------------------------------------

    if "forest" in pregunta or "random" in pregunta:

        return {
            "respuesta":
            "Random Forest combina múltiples árboles de decisión para obtener una predicción más robusta. Generalmente ofrece mejores resultados cuando existen relaciones no lineales entre las variables."
        }

    # ------------------------------------------------------
    # Mejor modelo
    # ------------------------------------------------------

    if "modelo" in pregunta:

        return {
            "respuesta":
            "El sistema muestra las predicciones de ambos modelos para facilitar la comparación. Normalmente se recomienda utilizar Random Forest cuando presenta un mejor desempeño sobre los datos históricos."
        }

    # ------------------------------------------------------
    # Predicción
    # ------------------------------------------------------

    if any(x in pregunta for x in [
        "prediccion",
        "predicción",
        "resultado",
        "ventas",
        "cantidad"
    ]):

        return {
            "respuesta":
            "La predicción representa la cantidad estimada de unidades que podrían venderse bajo las condiciones ingresadas (precio, promoción, mes, día y categoría). Es una estimación basada en datos históricos y sirve como apoyo para la toma de decisiones."
        }

    # ------------------------------------------------------
    # Inventario
    # ------------------------------------------------------

    if any(x in pregunta for x in [
        "inventario",
        "stock"
    ]):

        return {
            "respuesta":
            "La predicción puede utilizarse para planificar el inventario. Si se espera una alta demanda, es recomendable incrementar el stock para evitar quiebres."
        }

    # ------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------

    if "dashboard" in pregunta:

        return {
            "respuesta":
            "El dashboard permite visualizar las predicciones, comparar modelos y apoyar el análisis de ventas mediante indicadores fáciles de interpretar."
        }

    # ------------------------------------------------------
    # Saludo
    # ------------------------------------------------------

    if any(x in pregunta for x in [
        "hola",
        "buenas",
        "hi"
    ]):

        return {
            "respuesta":
            "¡Hola! Soy el asistente del sistema de predicción de ventas de Plaza Vea El Tambo. Puedes preguntarme sobre el funcionamiento del modelo, precio, promociones, categorías, inventario o interpretación de resultados."
        }

    # ------------------------------------------------------
    # Ayuda
    # ------------------------------------------------------

    return {
        "respuesta":
        """Puedo ayudarte con preguntas como:

• ¿Para qué sirve el sistema?
• ¿Qué significa la predicción?
• ¿Qué hace Random Forest?
• ¿Qué hace la Regresión Lineal?
• ¿Por qué influye el precio?
• ¿Por qué importa el mes?
• ¿Qué representa el día?
• ¿Qué significa promoción?
• ¿Para qué sirve la categoría?
• ¿Cómo ayuda al inventario?
• ¿Cuál es el mejor modelo?
"""
    }


# ==========================================================
# ENDPOINT PRINCIPAL
# ==========================================================

@app.get("/")
def home():

    return {
        "mensaje": "API de Predicción de Ventas - Plaza Vea El Tambo",
        "version": "2.0",
        "estado": "OK"
    }