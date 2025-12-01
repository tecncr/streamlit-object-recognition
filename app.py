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
from elevenlabs import ElevenLabs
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
if "audio_enabled" not in st.session_state:
    st.session_state.audio_enabled = False
if "pending_audio" not in st.session_state:
    st.session_state.pending_audio = None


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


def text_to_speech_elevenlabs(text: str, api_key: str) -> bytes | None:
    """Convierte texto a audio usando ElevenLabs y devuelve los bytes del audio."""
    try:
        logger.info("Iniciando conversión de texto a voz con ElevenLabs")
        client = ElevenLabs(api_key=api_key)
        
        # Generar audio usando la API correcta
        audio_generator = client.text_to_speech.convert(
            voice_id="JBFqnCBsd6RMkjVDRZzb",  # Rachel - voz femenina
            output_format="mp3_44100_128",
            text=text,
            model_id="eleven_multilingual_v2"  # Modelo multilingüe para español
        )
        
        # Convertir el generador a bytes
        audio_bytes = b"".join(audio_generator)
        logger.info("Conversión de texto a voz completada exitosamente")
        return audio_bytes
    except Exception as e:
        logger.error(f"Error en texto a voz: {str(e)}")
        st.error(f"Error al generar audio: {str(e)}")
        return None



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

        # Entrada de la clave API de Gemini
        api_key = st.text_input(
            "Clave API de Gemini",
            type="password",
            help="Ingresa tu clave API de Google Gemini"
        )

        if not api_key:
            st.warning("Ingresa tu clave API de Gemini para habilitar el análisis de imágenes.")
        
        # Entrada de la clave API de ElevenLabs
        elevenlabs_api_key = st.text_input(
            "Clave API de ElevenLabs",
            type="password",
            help="Ingresa tu clave API de ElevenLabs para texto a voz"
        )
        
        if not elevenlabs_api_key and st.session_state.tts_enabled:
            st.warning("Ingresa tu clave API de ElevenLabs para habilitar texto a voz.")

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

        # Configuración de optimización
        st.subheader("🔧 Optimización")
        
        # Umbral de similitud
        st.session_state.similarity_threshold = st.slider(
            "Sensibilidad de cambios",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.similarity_threshold,
            help="Mayor valor = solo analiza cuando hay cambios significativos"
        )
        
        # Nivel de logging
        log_level = st.selectbox(
            "Nivel de logging",
            options=["INFO", "DEBUG", "WARNING", "ERROR"],
            index=0,
            help="Nivel de detalle en los logs"
        )
        logger.setLevel(getattr(logging, log_level))
        
        # Contador de llamadas API
        st.metric("Llamadas a API", st.session_state.api_call_count)

        st.divider()

        # Botón de análisis manual
        analyze_now = st.button("🔍 Analizar ahora", use_container_width=True)
        force_analysis = st.checkbox(
            "Forzar análisis",
            value=False,
            help="Analiza aunque la imagen no haya cambiado"
        )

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
        
        # Botón para habilitar audio (requerido por políticas del navegador)
        if st.session_state.tts_enabled and not st.session_state.audio_enabled:
            st.warning("🔊 Haz clic en el botón para habilitar la reproducción automática de audio")
            if st.button("🔊 Habilitar Audio Automático", use_container_width=True, type="primary"):
                st.session_state.audio_enabled = True
                # Reproducir un sonido corto silencioso para desbloquear el audio
                st.components.v1.html("""
                <script>
                    // Crear un contexto de audio para desbloquear el autoplay
                    var audioContext = new (window.AudioContext || window.webkitAudioContext)();
                    if (audioContext.state === 'suspended') {
                        audioContext.resume();
                    }
                    // Crear un buffer silencioso y reproducirlo
                    var buffer = audioContext.createBuffer(1, 1, 22050);
                    var source = audioContext.createBufferSource();
                    source.buffer = buffer;
                    source.connect(audioContext.destination);
                    source.start();
                    console.log('Audio desbloqueado exitosamente');
                </script>
                """, height=0)
                st.rerun()
        elif st.session_state.tts_enabled and st.session_state.audio_enabled:
            st.success("🔊 Audio automático habilitado")
        
        description_placeholder = st.empty()
        audio_placeholder = st.empty()

        # Muestra la descripción actual
        if st.session_state.last_description:
            description_placeholder.info(st.session_state.last_description)
        else:
            description_placeholder.info("Esperando el análisis...")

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
                    with st.spinner("Analizando imagen..."):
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
                        description_placeholder.info(f"🔄 (Caché) {cached_description}")
                        logger.debug("Descripción recuperada del caché")
                    else:
                        description_placeholder.info(f"🔄 {st.session_state.last_description}")
                    st.session_state.last_analysis_time = current_time
                    description = st.session_state.last_description

                # Activa el texto a voz si está habilitado y hay una nueva descripción
                if st.session_state.tts_enabled and description and should_send_to_gemini and elevenlabs_api_key:
                    logger.debug("Generando audio con ElevenLabs...")
                    with st.spinner("Generando audio..."):
                        audio_bytes = text_to_speech_elevenlabs(description, elevenlabs_api_key)
                        if audio_bytes:
                            # Guardar el audio para reproducción
                            st.session_state.pending_audio = audio_bytes
                            
                            if st.session_state.audio_enabled:
                                # Mostrar reproductor con autoplay nativo de Streamlit
                                audio_placeholder.audio(audio_bytes, format="audio/mp3", autoplay=True)
                                
                                # JavaScript adicional para forzar reproducción
                                autoplay_script = """
                                <script>
                                (function() {
                                    function initAutoplay() {
                                        // Buscar elementos de audio en el documento padre (Streamlit)
                                        var audios = window.parent.document.querySelectorAll('audio');
                                        if (audios.length > 0) {
                                            var lastAudio = audios[audios.length - 1];
                                            lastAudio.muted = false;
                                            lastAudio.volume = 1.0;
                                            
                                            var playPromise = lastAudio.play();
                                            if (playPromise !== undefined) {
                                                playPromise.then(function() {
                                                    console.log('TTS reproduciendo exitosamente');
                                                }).catch(function(error) {
                                                    console.log('Reproducción fallida:', error);
                                                });
                                            }
                                        }
                                    }
                                    
                                    setTimeout(initAutoplay, 100);
                                    setTimeout(initAutoplay, 300);
                                    setTimeout(initAutoplay, 600);
                                })();
                                </script>
                                """
                                st.components.v1.html(autoplay_script, height=0)
                            else:
                                # Si el audio no está habilitado, mostrar el reproductor sin autoplay
                                audio_placeholder.audio(audio_bytes, format="audio/mp3")
                                st.info("💡 Habilita el audio automático para escuchar las descripciones")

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
