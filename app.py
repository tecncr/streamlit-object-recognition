"""
Aplicación de Reconocimiento de Objetos con Streamlit

Una aplicación web que captura video desde la cámara del usuario, envía
instantáneas periódicas a Gemini de Google para analizarlas y lee las
descripciones usando las API de texto a voz del navegador.
"""

import json
import time
from threading import Lock

import av
import google.generativeai as genai
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

# Configuración de la página
st.set_page_config(
    page_title="Reconocimiento de Objetos",
    page_icon="👁️",
    layout="wide"
)

# Inicializa el estado de sesión
if "last_analysis_time" not in st.session_state:
    st.session_state.last_analysis_time = 0
if "last_description" not in st.session_state:
    st.session_state.last_description = ""
if "tts_enabled" not in st.session_state:
    st.session_state.tts_enabled = True
if "analysis_interval" not in st.session_state:
    st.session_state.analysis_interval = 5


def analyze_image_with_gemini(image: Image.Image, api_key: str) -> str:
    """Envía una imagen a Gemini para su análisis y devuelve la descripción."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        prompt = """Describe lo que ves en esta imagen de forma clara y concisa.
        Enfócate en los objetos principales, personas o actividades visibles.
        Mantén tu respuesta breve (1 a 3 oraciones) y apta para texto a voz."""

        response = model.generate_content([prompt, image])
        return response.text
    except Exception as e:
        return f"Error al analizar la imagen: {str(e)}"


class VideoProcessor(VideoProcessorBase):
    """Procesa los cuadros de video provenientes de la cámara web."""

    def __init__(self):
        self.frame_lock = Lock()
        self.current_frame = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Recibe y almacena el cuadro actual."""
        img = frame.to_image()
        with self.frame_lock:
            self.current_frame = img
        return frame

    def get_frame(self) -> Image.Image | None:
        """Obtiene el cuadro actual."""
        with self.frame_lock:
            return self.current_frame


def main():
    """Función principal de la aplicación."""
    st.title("👁️ Reconocimiento de Objetos con IA")
    st.markdown(
        "Esta app captura video desde tu cámara, lo analiza con Gemini IA y "
        "lee las descripciones en voz alta."
    )

    # Configuración de la barra lateral
    with st.sidebar:
        st.header("⚙️ Configuración")

        # Entrada de la clave API
        api_key = st.text_input(
            "Clave API de Gemini",
            type="password",
            help="Ingresa tu clave API de Google Gemini"
        )

        if not api_key:
            st.warning("Ingresa tu clave API de Gemini para habilitar el análisis de imágenes.")

        st.divider()

        # Intervalo de análisis
        st.session_state.analysis_interval = st.slider(
            "Intervalo de análisis (segundos)",
            min_value=3,
            max_value=30,
            value=st.session_state.analysis_interval,
            help="Cada cuánto se analiza la transmisión de la cámara"
        )

        # Activación de texto a voz
        st.session_state.tts_enabled = st.checkbox(
            "Activar texto a voz",
            value=st.session_state.tts_enabled,
            help="Lee las descripciones en voz alta"
        )

        st.divider()

        # Botón de análisis manual
        analyze_now = st.button("🔍 Analizar ahora", use_container_width=True)

    # Área principal de contenido
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📹 Transmisión de la cámara")

        # WebRTC streamer para acceder a la cámara
        ctx = webrtc_streamer(
            key="object-recognition",
            video_processor_factory=VideoProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False},
        )

    with col2:
        st.subheader("📝 Descripción")
        description_placeholder = st.empty()

        # Muestra la descripción actual
        if st.session_state.last_description:
            description_placeholder.info(st.session_state.last_description)
        else:
            description_placeholder.info("Esperando el análisis...")

    # JavaScript para texto a voz
    tts_js = """
    <script>
    function speakText(text) {
        if ('speechSynthesis' in window) {
            // Cancela cualquier narración en curso
            window.speechSynthesis.cancel();

            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;
            window.speechSynthesis.speak(utterance);
        }
    }

    // Escucha eventos personalizados para activar la narración
    window.addEventListener('message', function(event) {
        if (event.data && event.data.type === 'speak') {
            speakText(event.data.text);
        }
    });
    </script>
    """
    st.components.v1.html(tts_js, height=0)

    # Procesa los cuadros y realiza el análisis
    if ctx.video_processor and api_key:
        current_time = time.time()
        should_analyze = (
            analyze_now or
            (current_time - st.session_state.last_analysis_time >=
             st.session_state.analysis_interval)
        )

        if should_analyze:
            frame = ctx.video_processor.get_frame()
            if frame is not None:
                with st.spinner("Analizando imagen..."):
                    description = analyze_image_with_gemini(frame, api_key)

                    st.session_state.last_description = description
                    st.session_state.last_analysis_time = current_time

                    description_placeholder.info(description)

                    # Activa el texto a voz si está habilitado
                    if st.session_state.tts_enabled and description:
                        # Usa json.dumps para escapar correctamente en JavaScript
                        safe_description = json.dumps(description)
                        tts_trigger = f"""
                        <script>
                        if ('speechSynthesis' in window) {{
                            window.speechSynthesis.cancel();
                            const utterance = new SpeechSynthesisUtterance({safe_description});
                            utterance.rate = 1.0;
                            utterance.pitch = 1.0;
                            utterance.volume = 1.0;
                            window.speechSynthesis.speak(utterance);
                        }}
                        </script>
                        """
                        st.components.v1.html(tts_trigger, height=0)

                    st.rerun()

    # Autoactualización usando el mecanismo de auto_refresh de Streamlit para el análisis periódico
    if ctx.state.playing and api_key:
        # Usa st.empty() con un temporizador para controlar la actualización
        refresh_interval = st.session_state.analysis_interval
        st_autorefresh = f"""
        <script>
        setTimeout(function() {{
            window.parent.postMessage({{type: 'streamlit:rerun'}}, '*');
        }}, {refresh_interval * 1000});
        </script>
        """
        st.components.v1.html(st_autorefresh, height=0)

    # Pie de página
    st.divider()
    st.caption(
        "💡 Consejo: Asegúrate de permitir el acceso a la cámara en tu navegador. "
        "La app analizará la transmisión automáticamente en intervalos regulares."
    )


if __name__ == "__main__":
    main()
