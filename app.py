
import streamlit as st
import requests
from PIL import Image
import io

st.set_page_config(page_title="ATMA - Portal Inteligente de Logistica", layout="wide")
st.title("🚜 ATMA - Sistema Hibrido de Clasificacion y Coordinacion Logistica")
st.markdown("---")

# URL de la API del Agente (Flask)
API_URL = "http://localhost:5000/agent/coordination"
HEALTH_URL = "http://localhost:5000/health"

# Verificacion de estado de la API
try:
    status = requests.get(HEALTH_URL).json()
    api_online = status.get("status") == "online"
except:
    api_online = False

# Barra lateral de control
st.sidebar.header("📡 Estado de la Infraestructura")
if api_online:
    st.sidebar.success("API REST: Conectada y en Linea")
else:
    st.sidebar.error("API REST: Desconectada (Inicie el servidor Flask)")

st.sidebar.info("Este portal coordina las solicitudes de movimiento de maquinaria agricola integrando algoritmos de NLP (SVM) y Vision (EfficientNetB0).")

# Division de Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("💬 Solicitud Conversacional (Texto)")
    texto_usuario = st.text_area(
        "Escriba su peticion o reporte de transporte:",
        placeholder="Ejemplo: Necesito urgentemente programar la entrega de la sembradora para mañana temprano..."
    )

with col2:
    st.subheader("📸 Verificacion Visual de Maquinaria (Imagen)")
    archivo_imagen = st.file_uploader("Cargar fotografia del equipo agricola:", type=["jpg", "jpeg", "png"])

    if archivo_imagen is not None:
        imagen = Image.open(archivo_imagen)
        st.image(imagen, caption="Imagen cargada por el usuario", use_container_width=True)

st.markdown("---")

if st.button("🚀 Procesar Solicitud con Agente Inteligente"):
    if not texto_usuario and archivo_imagen is None:
        st.warning("Debe ingresar al menos un texto o cargar una imagen.")
    else:
        with st.spinner("El agente hibrido esta analizando los datos..."):
            # Guardamos la imagen localmente de ser necesario o la simulamos para el API
            ruta_local_img = None
            if archivo_imagen is not None:
                # En un entorno real se subiria el binario o se guardaria de forma temporal
                with open("temp_web_upload.jpg", "wb") as f:
                    f.write(archivo_imagen.getbuffer())
                ruta_local_img = "temp_web_upload.jpg"

            # Payload para la API REST
            payload = {
                "texto": texto_usuario if texto_usuario else None,
                "ruta_imagen": ruta_local_img
            }

            try:
                # Si la API no esta en linea local, corremos la inferencia usando la logica importada del Agente
                # para garantizar funcionamiento directo
                if api_online:
                    response = requests.post(API_URL, json=payload)
                    resultado = response.json()
                else:
                    # Fallback directo al objeto Agente cargado en el kernel de Python
                    from __main__ import agente
                    resultado = agente.procesar_solicitud(texto=payload["texto"], ruta_imagen=payload["ruta_imagen"])

                # Despliegue de Resultados
                st.success("¡Analisis del Agente Completado!")

                res_col1, res_col2 = st.columns(2)

                with res_col1:
                    st.metric(label="Prioridad Asignada", value=resultado["analisis_reactivo"]["prioridad_asignada"])
                    st.markdown(f"**Accion Sugerida:** {resultado['accion_sugerida']}")

                with res_col2:
                    st.markdown("### 🧠 Capa Deliberativa (ML/DL)")
                    st.write(f"**Intencion**: {resultado['analisis_deliberativo']['intencion_detectada']}")
                    st.write(f"**Maquinaria Identificada**: {resultado['analisis_deliberativo']['maquinaria_detectada']}")
                    st.write(f"**Confianza de Deteccion**: {resultado['analisis_deliberativo']['confianza_visual']:.4f}")

                if resultado["analisis_reactivo"]["alerta_urgencia_disparada"]:
                    st.error("🚨 ALERTA GATILLO: La solicitud contiene terminos de atencion prioritaria o intencion de emergencia.")

            except Exception as e:
                st.error(f"Error al procesar la solicitud: {e}")
