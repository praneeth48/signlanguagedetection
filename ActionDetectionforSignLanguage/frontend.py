import streamlit as st
import subprocess
import os
import signal
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Sign Language Detection",
    layout="centered"
)

st.title("Real-Time Sign Language Detection")

st.write("This system detects hand gestures and converts them into text sentences.")

st.divider()

st.subheader("Choose Detection Mode")

mode = st.radio(
    "Select which detection engine to use:",
    [
        "Pretrained (recommended) -- no training needed, uses Google's gesture model",
        "Custom LSTM -- uses your trained model from train_model.py",
    ],
    index=0,
)

st.divider()

st.subheader("Controls")
st.write("Press **C** in the camera window to clear sentence")
st.write("Press **Q** in the camera window to quit detection")

st.divider()

if "Pretrained" in mode:
    st.subheader("Pretrained Gesture Mapping")
    st.markdown("""
    | Hand Gesture | Mapped Sign |
    |---|---|
    | Open Palm | hello |
    | Pointing Up | hello |
    | Thumb Up | thanks |
    | Victory / ILoveYou | thanks |
    | Closed Fist / Thumb Down | sorry |
    | None | idle |
    """)
    detect_script = os.path.join(SCRIPT_DIR, "pretrained_detect.py")
else:
    st.subheader("Supported Signs")
    st.write("hello, thanks, sorry, idle")
    detect_script = os.path.join(SCRIPT_DIR, "realtime_detect.py")

st.divider()

if "process" not in st.session_state:
    st.session_state.process = None

if st.button("Start Detection"):
    if st.session_state.process is None:
        if not os.path.exists(detect_script):
            st.error(f"Script not found at {detect_script}")
        else:
            try:
                st.session_state.process = subprocess.Popen(
                    [sys.executable, detect_script],
                    cwd=SCRIPT_DIR,
                )
                st.success("Detection started!")
            except Exception as e:
                st.error(f"Failed to start detection: {e}")
    else:
        st.warning("Detection already running.")

if st.button("Stop Detection"):
    if st.session_state.process is not None:
        try:
            st.session_state.process.terminate()
            st.session_state.process.wait(timeout=5)
        except Exception:
            st.session_state.process.kill()
        finally:
            st.session_state.process = None
            st.success("Detection stopped.")
    else:
        st.warning("Detection is not running.")

st.divider()

st.subheader("System Pipeline")

if "Pretrained" in mode:
    st.code("""
Camera
   |
MediaPipe Gesture Recognizer (pretrained)
   |
Hand Detection + Landmark Extraction
   |
Gesture Classification (7 gestures)
   |
Gesture-to-Sign Mapping
   |
Sentence Builder
""")
else:
    st.code("""
Camera
   |
MediaPipe Holistic (Pose + Hands)
   |
Keypoint Extraction (258 features)
   |
Normalization (scaler.json)
   |
LSTM Model (3 layers + Dense)
   |
Gesture Prediction
   |
Sentence Builder
""")
