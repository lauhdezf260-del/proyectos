
import streamlit as st
import requests
from PIL import Image
import io
import os
import json
import joblib
import numpy as np
from tensorflow import keras

st.set_page_config(page_title="ATMA - Portal Inteligente de Logística", layout="wide")
st.title("🚜 ATMA - Sistema Híbrido de Clasificación y Coordinación Logística")
st.markdown("---")

# ==========================================
# CLASE DEL AGENTE INTEGRADA PARA FUNCIONAMIENTO LOCAL/AUTÓNOMO
# ==========================================
class AgenteHibridoATMA:
    def __init__(self, ruta_svm="modelo_svm.pkl",
                 ruta_tfidf="vectorizador_tfidf.pkl",
                 ruta_cnn="mejor_modelo_cabecera.keras",
                 ruta_clases="clases.json"):
        
        # Intentar cargar desde la raíz primero (óptimo para tu GitHub plano)
        # Si no, buscar en la carpeta de resultados como fallback alternativo
        if not os.path.exists(ruta_svm):
            ruta_svm = os.path.join("resultados_texto_atma", "modelo_svm.pkl")
        if not os.path.exists(ruta_tfidf):
            ruta_tfidf = os.path.join("resultados_texto_atma", "vectorizador_tfidf.pkl")
        if not os.path.exists(ruta_cnn):
            ruta_cnn = os.path.join("resultados_visual_atma", "mejor_modelo_cabecera.keras")
        if not os.path.exists(ruta_clases):
            ruta_clases = os.path.join("resultados_visual_atma", "clases.json")

        try:
            self.vectorizador = joblib.load(ruta_tfidf)
            self.modelo_texto = joblib.load(ruta_svm)
            self.nlp_listo = True
        except Exception as e:
            self.nlp_listo = False

        try:
            self.modelo_visual = keras.models.load_model(ruta_cnn)
            if os.path.exists(ruta_clases):
                with open(ruta_clases, 'r') as f:
                    self.clases_visuales = json.load(f)
            else:
                self.clases_visuales = ['aspersora', 'cabezal', 'cosechadora', 'desespigadora', 'sembradora', 'tractor', 'trilladora']
            self.visual_listo = True
        except Exception as e:
            self.modelo_visual = None
            self.clases_visuales = ['aspersora', 'cabezal', 'cosechadora', 'desespigadora', 'sembradora', 'tractor', 'trilladora']
            self.visual_listo = False

    def procesar_solicitud(self, texto=None, ruta_imagen=None):
        intencion = "DESCONOCIDA"
        maquinaria = "DESCONOCIDA"
        confianza_visual = 0.0

        if texto and self.nlp_listo:
            texto_prep = texto.lower().strip()
            vector = self.vectorizador.transform([texto_prep])
            intencion = self.modelo_texto.predict(vector)[0]

        if ruta_imagen and self.visual_listo:
            try:
                img = keras.utils.load_img(ruta_imagen, target_size=(224, 224))
                arr = keras.utils.img_to_array(img)
                arr = np.expand_dims(arr, axis=0)
                preds = self.modelo_visual.predict(arr, verbose=0)[0]
                idx = np.argmax(preds)
                maquinaria = self.clases_visuales[idx]
                confianza_visual = float(preds[idx])
            except:
                maquinaria = "ERROR_PROCESAMIENTO"

        prioridad = "NORMAL"
        alerta_urgencia = False

        if texto and any(palabra in texto.lower() for palabra in ["urgente", "inmediato", "ahora", "rapido"]):
            prioridad = "ALTA"
            alerta_urgencia = True

        if intencion == "URGENCIA_CAMBIO":
            prioridad = "ALTA"

        return {
            "estado": "exito",
            "analisis_deliberativo": {
                "intencion_detectada": intencion,
                "maquinaria_detectada": maquinaria,
                "confianza_visual": round(confianza_visual, 4)
            },
            "analisis_reactivo": {
                "prioridad_asignada": prioridad,
                "alerta_urgencia_disparada": alerta_urgencia
            },
            "accion_sugerida": f"Asignar unidad logística para {maquinaria.upper()} con prioridad {prioridad}"
        }

# Inicializar agente de forma persistente en memoria
@st.cache_resource
def obtener_agente():
    return AgenteHibridoATMA()

agente_local = obtener_agente()

# Barra lateral de control e información
st.sidebar.header("📡 Estado de la Infraestructura")
if agente_local.nlp_listo and agente_local.visual_listo:
    st.sidebar.success("Modelos de IA: Cargados Correctamente")
elif agente_local.nlp_listo:
    st.sidebar.warning("Modelos de IA: NLP cargado / Visual no encontrado")
else:
    st.sidebar.error("Modelos de IA: No cargados. Verifique los archivos en el repositorio")

st.sidebar.info("Esta interfaz procesa solicitudes de movimiento de maquinaria agrícola ejecutando modelos NLP (SVM) y de Visión (EfficientNetB0) de forma autónoma.")

# División de Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("💬 Solicitud Conversacional (Texto)")
    texto_usuario = st.text_area(
        "Escriba su petición o reporte de transporte:",
        placeholder="Ejemplo: Necesito urgentemente programar la entrega de la sembradora para mañana temprano..."
    )

with col2:
    st.subheader("📸 Verificación Visual de Maquinaria (Imagen)")
    archivo_imagen = st.file_uploader("Cargar fotografía del equipo agrícola:", type=["jpg", "jpeg", "png"])

    if archivo_imagen is not None:
        imagen = Image.open(archivo_imagen)
        st.image(imagen, caption="Imagen cargada por el usuario", use_container_width=True)

st.markdown("---")

if st.button("🚀 Procesar Solicitud con Agente Inteligente"):
    if not texto_usuario and archivo_imagen is None:
        st.warning("Debe ingresar al menos un texto o cargar una imagen.")
    else:
        with st.spinner("El agente híbrido está analizando los datos... "):
            ruta_local_img = None
            if archivo_imagen is not None:
                with open("temp_web_upload.jpg", "wb") as f:
                    f.write(archivo_imagen.getbuffer())
                ruta_local_img = "temp_web_upload.jpg"

            try:
                resultado = agente_local.procesar_solicitud(texto=texto_usuario, ruta_imagen=ruta_local_img)

                st.success("¡Análisis del Agente Completado con Éxito!")

                res_col1, res_col2 = st.columns(2)

                with res_col1:
                    st.metric(label="Prioridad Asignada", value=resultado["analisis_reactivo"]["prioridad_asignada"])
                    st.markdown(f"**Acción Sugerida:** {resultado['accion_sugerida']}")

                with res_col2:
                    st.markdown("### 🧠 Capa Deliberativa (ML/DL)")
                    st.write(f"**Intención**: {resultado['analisis_deliberativo']['intencion_detectada']}")
                    st.write(f"**Maquinaria Identificada**: {resultado['analisis_deliberativo']['maquinaria_detectada']}")
                    st.write(f"**Confianza de Detección**: {resultado['analisis_deliberativo']['confianza_visual']:.4f}")

                if resultado["analisis_reactivo"]["alerta_urgencia_disparada"]:
                    st.error("🚨 ALERTA GATILLO: La solicitud contiene términos de atención prioritaria o intención de emergencia.")

            except Exception as e:
                st.error(f"Error al procesar la solicitud: {e}")
