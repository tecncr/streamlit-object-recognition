# streamlit-object-recognition

A Streamlit web app that "sees" for the user by capturing video from the camera, analyzing it with Google's Gemini AI, and reading descriptions aloud using the browser's Text-to-Speech APIs.

## Features

- 📹 **Live Camera Feed**: Captures video directly from your webcam using WebRTC
- 🤖 **AI-Powered Analysis**: Sends periodic snapshots to Google's Gemini AI for object recognition and scene description
- 🔊 **Text-to-Speech**: Reads the AI-generated descriptions aloud using the browser's native TTS APIs
- ⚙️ **Configurable Settings**: Adjust analysis interval and toggle TTS on/off

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/tecncr/streamlit-object-recognition.git
   cd streamlit-object-recognition
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Get a Gemini API key:
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key

## Usage

1. Run the app:
   ```bash
   streamlit run app.py
   ```

2. Open your browser and navigate to the URL shown (typically `http://localhost:8501`)

3. Enter your Gemini API key in the sidebar

4. Allow camera access when prompted

5. The app will automatically analyze the camera feed at regular intervals and read the descriptions aloud

## Configuration

In the sidebar, you can configure:

- **Analysis Interval**: How often to analyze the camera feed (3-30 seconds)
- **Text-to-Speech**: Enable/disable audio descriptions
- **Analyze Now**: Manually trigger an analysis

## Requirements

- Python 3.9+
- A webcam
- A modern browser with WebRTC and SpeechSynthesis support
- A Google Gemini API key

## License

MIT License
