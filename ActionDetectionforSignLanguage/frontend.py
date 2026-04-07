import streamlit as st
import subprocess
import os
import signal

st.set_page_config(
    page_title="Sign Language Detection",
    layout="centered"
)

st.title("🖐️ Real-Time Sign Language Detection")

st.write("This system detects hand gestures and converts them into text sentences.")

st.divider()

st.subheader("Controls")

st.write("Press **C** in the camera window → Clear sentence")
st.write("Press **Q** in the camera window → Quit detection")

st.divider()

st.subheader("Supported Signs")

st.write("• hello")
st.write("• thanks")
st.write("• sorry")

st.divider()

process = None

if "process" not in st.session_state:
    st.session_state.process = None


# START DETECTION
if st.button("▶ Start Detection"):

    if st.session_state.process is None:

        st.session_state.process = subprocess.Popen(
            ["python", "realtime_detect.py"]
        )

        st.success("Detection started!")

    else:
        st.warning("Detection already running.")


# STOP DETECTION
if st.button("⏹ Stop Detection"):

    if st.session_state.process is not None:

        os.kill(st.session_state.process.pid, signal.SIGTERM)
        st.session_state.process = None

        st.success("Detection stopped.")

    else:
        st.warning("Detection is not running.")


st.divider()

st.subheader("System Pipeline")

st.code("""
Camera
   ↓
MediaPipe Pose + Hands
   ↓
Keypoint Extraction
   ↓
LSTM Model
   ↓
Gesture Prediction
   ↓
Sentence Builder
""")

st.success("System Ready 🚀")