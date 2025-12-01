"""
Aplicación de Reconocimiento de Objetos con Streamlit

Una aplicación web que captura video desde la cámara del usuario, envía
instantáneas periódicas a Gemini de Google para analizarlas y lee las
descripciones usando las API de texto a voz del navegador.
"""

import hashlib
import io
import json
import logging
import time
from threading import Lock

import av
import google.generativeai as genai
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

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
if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None
if "image_cache" not in st.session_state:
    st.session_state.image_cache = {}
if "similarity_threshold" not in st.session_state:
    st.session_state.similarity_threshold = 0.95
if "api_call_count" not in st.session_state:
    st.session_state.api_call_count = 0
if "pending_tts_text" not in st.session_state:
    st.session_state.pending_tts_text = None


def calculate_image_hash(image: Image.Image) -> str:
    """Calcula un hash de la imagen para detectar cambios significativos."""
    # Redimensionar a un tamaño pequeño para comparación rápida
    small_image = image.resize((16, 16), Image.Resampling.LANCZOS)
    # Convertir a escala de grises
    grayscale = small_image.convert('L')
    # Calcular hash
    img_bytes = io.BytesIO()
    grayscale.save(img_bytes, format='PNG')
    return hashlib.md5(img_bytes.getvalue()).hexdigest()


def images_are_similar(hash1: str, hash2: str) -> bool:
    """Compara dos hashes de imagen para determinar si son similares."""
    if hash1 is None or hash2 is None:
        return False
    return hash1 == hash2


def analyze_image_with_gemini(image: Image.Image, api_key: str) -> str:
    """Envía una imagen a Gemini para su análisis y devuelve la descripción."""
    try:
        logger.info("Iniciando análisis de imagen con Gemini")
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        prompt = """Describe lo que ves en esta imagen de forma clara y concisa.
        Enfócate en los objetos principales, personas o actividades visibles.
        Mantén tu respuesta breve (1 a 3 oraciones) y apta para texto a voz."""

        response = model.generate_content([prompt, image])
        logger.info("Análisis completado exitosamente")
        st.session_state.api_call_count += 1
        logger.debug(f"Total de llamadas a la API: {st.session_state.api_call_count}")
        return response.text
    except Exception as e:
        logger.error(f"Error al analizar imagen: {str(e)}")
        return f"Error al analizar la imagen: {str(e)}"


def generate_tts_script(text: str, lang: str = "es-ES") -> str:
    """Genera el script JavaScript para usar la Web Speech API del navegador."""
    # Escapar comillas y caracteres especiales para JavaScript
    escaped_text = text.replace('\\', '\\\\').replace("'", "\\'").replace('"', '\\"').replace('\n', ' ').replace('\r', '')
    
    return f"""
    <script>
    (function() {{
        // Acceder al objeto speechSynthesis del documento padre (fuera del iframe)
        var synth = window.parent.speechSynthesis || window.speechSynthesis;
        
        if (!synth) {{
            console.error('Web Speech API no disponible');
            return;
        }}
        
        // Cancelar cualquier síntesis en curso
        synth.cancel();
        
        function speak() {{
            // Crear el utterance
            var utterance = new SpeechSynthesisUtterance("{escaped_text}");
            utterance.lang = "{lang}";
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;
            
            // Buscar una voz en español si está disponible
            var voices = synth.getVoices();
            var spanishVoice = voices.find(function(voice) {{
                return voice.lang.startsWith('es');
            }});
            
            if (spanishVoice) {{
                utterance.voice = spanishVoice;
                console.log('Usando voz:', spanishVoice.name);
            }}
            
            utterance.onstart = function() {{
                console.log('TTS iniciado');
            }};
            
            utterance.onend = function() {{
                console.log('TTS finalizado');
            }};
            
            utterance.onerror = function(event) {{
                console.error('Error TTS:', event.error);
            }};
            
            // Reproducir
            synth.speak(utterance);
        }}
        
        // Las voces pueden no estar cargadas inmediatamente
        if (synth.getVoices().length > 0) {{
            speak();
        }} else {{
            // Esperar a que las voces se carguen
            synth.onvoiceschanged = function() {{
                speak();
            }};
            // Fallback: intentar de todos modos después de un breve delay
            setTimeout(speak, 100);
        }}
    }})();
    </script>
    """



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
    st.title("👁️ Asistente Visual en Vivo")
    st.caption(
        "Convierte tu cámara en un narrador inteligente impulsado por Gemini."
    )

    intro_col_left, intro_col_right = st.columns([3, 2])
    with intro_col_left:
        st.markdown(
            "**Cómo empezar:**\n"
            "- Permite el acceso a tu cámara cuando se te solicite.\n"
            "- Añade tu clave de Gemini en el panel lateral izquierdo.\n"
            "- Ajusta la frecuencia de análisis y la narración a tu gusto."
        )

    with intro_col_right:
        st.info(
            "Usa el panel lateral para conectar la API y personalizar la experiencia."
        )
        st.metric("Intervalo actual", f"{st.session_state.analysis_interval} s")
        tts_status = "Activo" if st.session_state.tts_enabled else "Inactivo"
        st.metric("Narración", tts_status)

    st.divider()

    # Configuración de la barra lateral
    with st.sidebar:
        st.markdown("## 🛠️ Panel de control")
        st.caption("Configura la conexión a Gemini y los ajustes inteligentes.")

        # Entrada de la clave API de Gemini
        api_key = st.text_input(
            "Clave API de Gemini",
            type="password",
            help="Coloca tu clave privada de Google Gemini para activar el análisis."
        )

        if not api_key:
            st.warning(
                "Ingresa tu clave API de Gemini para habilitar el reconocimiento visual."
            )

        st.divider()

        # Intervalo de análisis
        st.session_state.analysis_interval = st.slider(
            "Frecuencia de análisis (segundos)",
            min_value=3,
            max_value=30,
            value=st.session_state.analysis_interval,
            help="Determina cada cuántos segundos se interpreta la escena."
        )

        # Activación de texto a voz
        st.session_state.tts_enabled = st.checkbox(
            "Narración en voz alta",
            value=st.session_state.tts_enabled,
            help="Activa la voz automática con la descripción detectada."
        )

        st.divider()

        # Configuración de optimización
        st.subheader("🔧 Ajustes avanzados")
        
        # Umbral de similitud
        st.session_state.similarity_threshold = st.slider(
            "Sensibilidad de cambios",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.similarity_threshold,
            help="Mayor valor = se analiza solo si hay cambios muy notorios."
        )
        
        # Nivel de logging
        log_level = st.selectbox(
            "Nivel de logging",
            options=["INFO", "DEBUG", "WARNING", "ERROR"],
            index=0,
            help="Controla la cantidad de detalle registrada en los logs."
        )
        logger.setLevel(getattr(logging, log_level))
        
        # Contador de llamadas API
        st.metric("Llamadas acumuladas", st.session_state.api_call_count)

        st.divider()

        # Botón de análisis manual
        analyze_now = st.button("🚀 Analizar al instante", use_container_width=True)
        force_analysis = st.checkbox(
            "Ignorar detección de cambios",
            value=False,
            help="Obliga un nuevo análisis incluso si la imagen parece igual."
        )

    # Área principal de contenido
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("🎥 Vista en directo")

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
        st.subheader("📝 Relato generado")
        
        if st.session_state.tts_enabled:
            st.info("🔊 Narración automática activa (Web Speech API)")
        
        description_placeholder = st.empty()
        tts_placeholder = st.empty()

        # Muestra la descripción actual
        if st.session_state.last_description:
            description_placeholder.info(st.session_state.last_description)
        else:
            description_placeholder.info("Esperando la primera descripción...")
        
        # Reproducir TTS pendiente (después del rerun)
        if st.session_state.pending_tts_text:
            tts_script = generate_tts_script(st.session_state.pending_tts_text)
            with tts_placeholder:
                st.components.v1.html(tts_script, height=0)
            st.session_state.pending_tts_text = None

    # Contenedor para el trigger de TTS (ya no se usa pero se mantiene por compatibilidad)
    # tts_container = st.empty()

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
                logger.debug("Frame capturado, calculando hash...")
                
                # Calcular hash de la imagen actual
                current_hash = calculate_image_hash(frame)
                logger.debug(f"Hash de imagen: {current_hash}")
                
                # Verificar si la imagen ha cambiado significativamente
                is_similar = images_are_similar(current_hash, st.session_state.last_image_hash)
                
                # Decidir si analizar
                should_send_to_gemini = (
                    not is_similar or 
                    force_analysis or 
                    st.session_state.last_image_hash is None
                )
                
                if should_send_to_gemini:
                    logger.info("Imagen ha cambiado, enviando a Gemini...")
                    with st.spinner("Interpretando la escena..."):
                        description = analyze_image_with_gemini(frame, api_key)

                        st.session_state.last_description = description
                        st.session_state.last_analysis_time = current_time
                        st.session_state.last_image_hash = current_hash
                        
                        # Guardar en caché
                        st.session_state.image_cache[current_hash] = description
                        logger.debug(f"Descripción guardada en caché. Total en caché: {len(st.session_state.image_cache)}")

                        description_placeholder.info(description)
                else:
                    logger.info("Imagen similar a la anterior, reutilizando descripción del caché")
                    # Usar descripción en caché si existe
                    if current_hash in st.session_state.image_cache:
                        cached_description = st.session_state.image_cache[current_hash]
                        st.session_state.last_description = cached_description
                        description_placeholder.info(f"♻️ (Desde caché) {cached_description}")
                        logger.debug("Descripción recuperada del caché")
                    else:
                        description_placeholder.info(f"♻️ {st.session_state.last_description}")
                    st.session_state.last_analysis_time = current_time
                    description = st.session_state.last_description

                # Activa el texto a voz si está habilitado y hay una nueva descripción
                if st.session_state.tts_enabled and description and should_send_to_gemini:
                    logger.debug("Guardando texto para TTS...")
                    st.session_state.pending_tts_text = description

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
        "💡 Consejo: Permite el acceso a la cámara y mantén la pestaña activa para "
        "recibir nuevas descripciones en cada intervalo configurado."
    )


if __name__ == "__main__":
    main()
