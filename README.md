# Predictor de Ventas - Plaza Vea El Tambo

Aplicación desarrollada para el curso de Inteligencia de Negocios.

El sistema utiliza modelos de Machine Learning para estimar la cantidad de ventas de un producto considerando variables como:

- Precio
- Promoción
- Mes
- Día de la semana
- Categoría del producto

Además, incorpora:

- Dashboard interactivo desarrollado con Streamlit.
- API REST desarrollada con FastAPI.
- Comparación entre Regresión Lineal y Random Forest.
- Interpretación automática de resultados.
- Chatbot de apoyo para interpretar las predicciones.

---

## Tecnologías utilizadas

- Python
- FastAPI
- Streamlit
- Scikit-Learn
- Pandas
- Joblib

---

# Instalación

## 1. Clonar el repositorio

```bash
git clone https://github.com/lexus210/plaza_vea_final.git
cd plaza_vea_final
```

---

## 2. Instalar dependencias

Backend

```bash
cd backend
pip install -r requirements.txt
```

Frontend

```bash
cd ../frontend
pip install -r requirements.txt
```

---

## 3. Ejecutar el Backend

Desde la carpeta backend

```bash
python -m uvicorn main:app --reload
```

La API estará disponible en

```
http://127.0.0.1:8000
```

Documentación

```
http://127.0.0.1:8000/docs
```

---

## 4. Ejecutar el Frontend

Desde la carpeta frontend

```bash
streamlit run app.py
```

La aplicación estará disponible en

```
http://localhost:8501
```