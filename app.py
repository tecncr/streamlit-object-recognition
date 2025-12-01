"""
Streamlit Object Recognition App

A web app that captures video from the user's camera, sends periodic snapshots
to Google's Gemini AI for analysis, and reads the descriptions using the
browser's Text-to-Speech APIs.
"""

import json
import time
from threading import Lock

import av
import google.generativeai as genai
import streamlit as st
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

# Page configuration
st.set_page_config(
    page_title="Object Recognition",
    page_icon="👁️",
    layout="wide"
)

# Initialize session state
if "last_analysis_time" not in st.session_state:
    st.session_state.last_analysis_time = 0
if "last_description" not in st.session_state:
    st.session_state.last_description = ""
if "tts_enabled" not in st.session_state:
    st.session_state.tts_enabled = True
if "analysis_interval" not in st.session_state:
    st.session_state.analysis_interval = 5


def analyze_image_with_gemini(image: Image.Image, api_key: str) -> str:
    """Send an image to Gemini for analysis and return the description."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        prompt = """Describe what you see in this image in a clear, concise way.
        Focus on the main objects, people, or activities visible.
        Keep your response brief (1-3 sentences) and suitable for text-to-speech."""

        response = model.generate_content([prompt, image])
        return response.text
    except Exception as e:
        return f"Error analyzing image: {str(e)}"


class VideoProcessor(VideoProcessorBase):
    """Process video frames from the webcam."""

    def __init__(self):
        self.frame_lock = Lock()
        self.current_frame = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Receive and store the current frame."""
        img = frame.to_image()
        with self.frame_lock:
            self.current_frame = img
        return frame

    def get_frame(self) -> Image.Image | None:
        """Get the current frame."""
        with self.frame_lock:
            return self.current_frame


def main():
    """Main application function."""
    st.title("👁️ Object Recognition with AI")
    st.markdown(
        "This app captures video from your camera, analyzes it with Gemini AI, "
        "and reads the descriptions aloud."
    )

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Settings")

        # API Key input
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Enter your Google Gemini API key"
        )

        if not api_key:
            st.warning("Please enter your Gemini API key to enable image analysis.")

        st.divider()

        # Analysis interval
        st.session_state.analysis_interval = st.slider(
            "Analysis Interval (seconds)",
            min_value=3,
            max_value=30,
            value=st.session_state.analysis_interval,
            help="How often to analyze the camera feed"
        )

        # TTS toggle
        st.session_state.tts_enabled = st.checkbox(
            "Enable Text-to-Speech",
            value=st.session_state.tts_enabled,
            help="Read descriptions aloud"
        )

        st.divider()

        # Manual analysis button
        analyze_now = st.button("🔍 Analyze Now", use_container_width=True)

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📹 Camera Feed")

        # WebRTC streamer for camera access
        ctx = webrtc_streamer(
            key="object-recognition",
            video_processor_factory=VideoProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False},
        )

    with col2:
        st.subheader("📝 Description")
        description_placeholder = st.empty()

        # Display current description
        if st.session_state.last_description:
            description_placeholder.info(st.session_state.last_description)
        else:
            description_placeholder.info("Waiting for analysis...")

    # JavaScript for Text-to-Speech
    tts_js = """
    <script>
    function speakText(text) {
        if ('speechSynthesis' in window) {
            // Cancel any ongoing speech
            window.speechSynthesis.cancel();

            const utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;
            window.speechSynthesis.speak(utterance);
        }
    }

    // Listen for custom events to trigger speech
    window.addEventListener('message', function(event) {
        if (event.data && event.data.type === 'speak') {
            speakText(event.data.text);
        }
    });
    </script>
    """
    st.components.v1.html(tts_js, height=0)

    # Process frames and analyze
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
                with st.spinner("Analyzing image..."):
                    description = analyze_image_with_gemini(frame, api_key)

                    st.session_state.last_description = description
                    st.session_state.last_analysis_time = current_time

                    description_placeholder.info(description)

                    # Trigger TTS if enabled
                    if st.session_state.tts_enabled and description:
                        # Use json.dumps for proper JavaScript escaping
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

    # Auto-refresh using Streamlit's auto_refresh mechanism for periodic analysis
    if ctx.state.playing and api_key:
        # Use st.empty() with a timer for controlled refresh
        refresh_interval = st.session_state.analysis_interval
        st_autorefresh = f"""
        <script>
        setTimeout(function() {{
            window.parent.postMessage({{type: 'streamlit:rerun'}}, '*');
        }}, {refresh_interval * 1000});
        </script>
        """
        st.components.v1.html(st_autorefresh, height=0)

    # Footer
    st.divider()
    st.caption(
        "💡 Tip: Make sure to allow camera access in your browser. "
        "The app will automatically analyze the camera feed at regular intervals."
    )


if __name__ == "__main__":
    main()
