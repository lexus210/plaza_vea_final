import streamlit as st
import requests
import pandas as pd

# =====================================================
# CONFIGURACIÓN
# =====================================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Predicción de Ventas - Plaza Vea El Tambo",
    page_icon="📈",
    layout="wide"
)

# =====================================================
# ESTILOS
# =====================================================

st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

h1{
    color:#d71920;
}

h2{
    color:#1f2937;
}

.stButton>button{
    background:#d71920;
    color:white;
    border-radius:8px;
    width:100%;
    height:50px;
    font-size:18px;
}

.metric-box{
    background:white;
    padding:15px;
    border-radius:10px;
    box-shadow:0px 0px 8px rgba(0,0,0,.12);
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# CABECERA
# =====================================================

st.title("📈 Predicción de Ventas - Plaza Vea El Tambo")

st.write("""
Este sistema utiliza **Machine Learning** para estimar la cantidad de ventas
esperadas según el comportamiento histórico de Plaza Vea.

El objetivo es apoyar la toma de decisiones relacionadas con:

- 📦 Inventario
- 💲 Precio
- 🎯 Promociones
- 📅 Estacionalidad
- 📊 Gestión comercial
""")

st.divider()

# =====================================================
# DASHBOARD
# =====================================================

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric(
        "Modelos IA",
        "2",
        "Activos"
    )

with c2:
    st.metric(
        "Variables",
        "5"
    )

with c3:
    st.metric(
        "Algoritmos",
        "Regresión + RF"
    )

with c4:
    st.metric(
        "Estado",
        "Online"
    )

st.divider()

st.subheader("📋 Ingrese la información para realizar la predicción")

col1,col2 = st.columns(2)

with col1:

    precio = st.number_input(
        "Precio del producto (S/.)",
        min_value=0.50,
        value=15.00,
        step=0.50,
        help="Precio unitario del producto."
    )

    promocion = st.selectbox(
        "¿Existe promoción?",
        [
            0,
            1
        ],
        format_func=lambda x:"No" if x==0 else "Sí"
    )

    categoria = st.selectbox(
        "Categoría",
        [
            "Abarrotes",
            "Bebidas",
            "Carnes",
            "Lácteos",
            "Limpieza"
        ]
    )

with col2:

    meses = {
        "Enero":1,
        "Febrero":2,
        "Marzo":3,
        "Abril":4,
        "Mayo":5,
        "Junio":6,
        "Julio":7,
        "Agosto":8,
        "Septiembre":9,
        "Octubre":10,
        "Noviembre":11,
        "Diciembre":12
    }

    mes_nombre = st.selectbox(
        "Mes",
        list(meses.keys())
    )

    mes = meses[mes_nombre]

    dias = {
        "Lunes":1,
        "Martes":2,
        "Miércoles":3,
        "Jueves":4,
        "Viernes":5,
        "Sábado":6,
        "Domingo":7
    }

    dia_nombre = st.selectbox(
        "Día de la semana",
        list(dias.keys())
    )

    dia = dias[dia_nombre]

st.info("""
💡 **¿Qué significan estas variables?**

**Precio:** valor de venta del producto.

**Promoción:** indica únicamente si existió o no una promoción.

**Mes:** permite identificar temporadas donde históricamente existen más ventas.

**Día:** ayuda al modelo a reconocer diferencias entre días laborales y fines de semana.

**Categoría:** cada tipo de producto tiene un comportamiento distinto de ventas.
""")

predecir = st.button("📈 Generar Predicción")

# =====================================================
# PREDICCIÓN
# =====================================================

if predecir:

    datos = {
        "precio": float(precio),
        "promocion": int(promocion),
        "mes": int(mes),
        "dia": int(dia),
        "categoria": categoria
    }

    with st.spinner("Analizando información histórica..."):

        try:

            response = requests.post(
                f"{API_URL}/predict",
                json=datos,
                timeout=20
            )

            if response.status_code != 200:
                st.error("No fue posible conectarse con el servidor.")
                st.stop()

            data = response.json()

            if "error" in data:
                st.error(data["error"])
                st.stop()

        except Exception:

            st.error("El backend no está disponible.")

            st.info("""
Verifique que FastAPI esté ejecutándose:

python -m uvicorn main:app --reload
""")

            st.stop()

    st.divider()

    st.header("📊 Resultado de la Predicción")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            label="Regresión Lineal",
            value=f'{data["regresion_lineal"]:.2f}'
        )

    with c2:

        st.metric(
            label="Random Forest",
            value=f'{data["random_forest"]:.2f}'
        )

    with c3:

        st.metric(
            label="Predicción Final",
            value=f'{data["prediccion_final"]:.2f}'
        )

    st.success(
        f"Modelo recomendado: **{data['mejor_modelo']}**"
    )

    st.divider()

    st.subheader("📖 Interpretación")

    pred = data["prediccion_final"]

    if pred >= 80:

        st.success("""
### Alta demanda esperada

El modelo identifica un escenario donde existe una elevada probabilidad
de ventas.

Se recomienda:

- Incrementar inventario.
- Preparar reposición.
- Mantener disponibilidad del producto.
""")

    elif pred >= 40:

        st.warning("""
### Demanda moderada

El comportamiento esperado corresponde a un volumen medio de ventas.

Se recomienda:

- Mantener el stock.
- Monitorear diariamente.
- Evaluar promociones adicionales.
""")

    else:

        st.error("""
### Baja demanda esperada

El modelo estima pocas ventas bajo las condiciones ingresadas.

Puede evaluarse:

- Reducir precio.
- Aplicar promociones.
- Reubicar inventario.
""")

    st.divider()

    st.subheader("🧠 Insight generado por IA")

    st.info(data["insight"])

    st.subheader("📌 Recomendación Gerencial")

    st.success(data["recomendacion"])

    st.divider()

    st.subheader("📚 ¿Cómo interpretar los resultados?")

    st.markdown("""

### Regresión Lineal

Es un modelo matemático sencillo que encuentra relaciones lineales entre las variables.
Su principal ventaja es que resulta fácil de interpretar.

---

### Random Forest

Es un conjunto de múltiples árboles de decisión que aprende patrones más complejos.
Generalmente ofrece una mejor precisión cuando existen relaciones no lineales.

---

### Predicción Final

Corresponde a la estimación de unidades que podrían venderse considerando:

- Precio
- Promoción
- Mes
- Día de la semana
- Categoría

La predicción sirve como apoyo para la planificación comercial y no representa una cantidad exacta garantizada.

""")
    
    
# =====================================================
# CHATBOT
# =====================================================

st.divider()

st.header("🤖 Asistente Inteligente")

st.write("""
Este asistente puede ayudarte a comprender cómo funciona el sistema y cómo interpretar los resultados obtenidos.
""")

ejemplos = [
    "¿Para qué sirve este sistema?",
    "¿Qué significa la predicción?",
    "¿Por qué influye el precio?",
    "¿Qué representa el mes?",
    "¿Qué representa el día?",
    "¿Qué significa promoción?",
    "¿Qué hace Random Forest?",
    "¿Qué hace la Regresión Lineal?",
    "¿Cuál es el mejor modelo?",
    "¿Cómo ayuda al inventario?"
]

with st.expander("💡 Ejemplos de preguntas"):

    for e in ejemplos:
        st.write("•", e)

if "historial" not in st.session_state:
    st.session_state.historial = []

pregunta = st.text_input(
    "Escriba su consulta",
    placeholder="Ejemplo: ¿Qué significa la predicción?"
)

col1,col2 = st.columns([1,1])

with col1:

    enviar = st.button("Enviar")

with col2:

    borrar = st.button("Limpiar conversación")

if borrar:

    st.session_state.historial = []

if enviar:

    if pregunta.strip() != "":

        try:

            response = requests.post(

                f"{API_URL}/chat",

                json={
                    "pregunta": pregunta
                },

                timeout=20

            )

            respuesta = response.json()["respuesta"]

        except:

            respuesta = "No fue posible conectar con el servidor."

        st.session_state.historial.append(

            ("🧑 Usuario", pregunta)

        )

        st.session_state.historial.append(

            ("🤖 Asistente", respuesta)

        )

if len(st.session_state.historial):

    st.subheader("Conversación")

    for autor,texto in st.session_state.historial:

        if "Usuario" in autor:

            st.markdown(

                f"""
<div style='background:#eef2ff;
padding:12px;
border-radius:10px;
margin-bottom:8px;'>

<b>{autor}</b><br>
{texto}

</div>
""",

                unsafe_allow_html=True

            )

        else:

            st.markdown(

                f"""
<div style='background:#f4f4f4;
padding:12px;
border-radius:10px;
margin-bottom:8px;'>

<b>{autor}</b><br>
{texto}

</div>
""",

                unsafe_allow_html=True

            )

st.divider()

st.header("📌 Acerca del Sistema")

st.info("""

Este sistema fue desarrollado como una aplicación de Inteligencia de Negocios
para apoyar la toma de decisiones comerciales.

Los modelos fueron entrenados utilizando datos históricos de ventas.

La predicción considera:

• Precio

• Promoción

• Mes

• Día de la semana

• Categoría

Los resultados obtenidos constituyen una estimación basada en patrones
históricos y sirven como apoyo para:

✅ Gestión de inventario

✅ Planificación comercial

✅ Evaluación de promociones

✅ Toma de decisiones

""")

st.divider()

st.caption(
"Predicción de Ventas - Plaza Vea El Tambo | Machine Learning | Streamlit + FastAPI"
)