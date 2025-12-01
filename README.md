# streamlit-object-recognition

Aplicación web construida con Streamlit que "ve" por el usuario capturando video de la cámara, analizándolo con Gemini de Google y leyendo las descripciones en voz alta mediante las API de texto a voz del navegador.

## Características

- 📹 **Transmisión en vivo**: Captura video directamente desde tu cámara web usando WebRTC
- 🤖 **Análisis con IA**: Envía instantáneas periódicas a Gemini de Google para reconocer objetos y describir la escena
- 🔊 **Texto a voz**: Lee en voz alta las descripciones generadas por la IA utilizando las API nativas de TTS del navegador
- ⚙️ **Configuración flexible**: Ajusta el intervalo de análisis y activa o desactiva el texto a voz

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/tecncr/streamlit-object-recognition.git
   cd streamlit-object-recognition
   ```

2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Obtén una clave API de Gemini:
   - Visita [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Crea una nueva clave API

## Uso

1. Ejecuta la app:
   ```bash
   streamlit run app.py
   ```

2. Abre tu navegador y ve a la URL mostrada (normalmente `http://localhost:8501`)

3. Ingresa tu clave API de Gemini en la barra lateral

4. Permite el acceso a la cámara cuando se solicite

5. La app analizará automáticamente la transmisión de la cámara en intervalos regulares y leerá las descripciones en voz alta

## Configuración

En la barra lateral puedes configurar:

- **Intervalo de análisis**: Cada cuánto se analiza la transmisión (3-30 segundos)
- **Texto a voz**: Activa o desactiva las descripciones en audio
- **Analizar ahora**: Dispara un análisis manualmente

## Requisitos

- Python 3.9+
- Una cámara web
- Un navegador moderno con soporte para WebRTC y SpeechSynthesis
- Una clave API de Google Gemini

## Licencia

Licencia MIT
