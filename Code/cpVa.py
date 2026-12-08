
import streamlit as st
import cv2
import time
import os
import math
import queue
import threading
import tempfile
import pygame

from gtts import gTTS
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from av import VideoFrame


# ==================================================
# 1. STREAMLIT CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Vision Alert",
    page_icon="🚗",
    layout="wide"
)


# ==================================================
# 2. LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()

# Automatically retrieve class names
classNames = model.names


# ==================================================
# 3. AUDIO ALERT SYSTEM
# ==================================================

@st.cache_resource
def initialize_audio():

    audio_queue = queue.Queue(maxsize=3)

    def audio_worker():

        try:
            pygame.mixer.init()
        except Exception as e:
            print("Audio initialization error:", e)
            return

        while True:

            text = audio_queue.get()
            filename = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".mp3",
                    delete=False
                ) as temp:

                    filename = temp.name

                # Generate speech
                tts = gTTS(text=text, lang="en")
                tts.save(filename)

                # Play audio
                pygame.mixer.music.load(filename)
                pygame.mixer.music.play()

                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)

                pygame.mixer.music.unload()

            except Exception as e:

                print("Audio playback error:", e)

            finally:

                if filename and os.path.exists(filename):
                    os.remove(filename)

                audio_queue.task_done()

    audio_thread = threading.Thread(
        target=audio_worker,
        daemon=True
    )

    audio_thread.start()

    return audio_queue


audio_queue = initialize_audio()


def speak(text):

    try:
        audio_queue.put_nowait(text)

    except queue.Full:
        print("Audio queue full. Alert skipped.")


# ==================================================
# 4. TRAFFIC SIGN DETECTION
# ==================================================

def detect_signs(
    frame,
    last_label=None,
    last_alert_time=0
):

    results = model(frame, verbose=False)

    detected_label = None
    current_time = time.time()

    for result in results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])
            cls = int(box.cls[0])

            label = classNames.get(cls, "Unknown")

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                3
            )

            # Display class and confidence
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Audio alert
            if confidence > 0.8:

                if (
                    label != last_label
                    or current_time - last_alert_time > 5
                ):

                    detected_label = label
                    last_alert_time = current_time

    if detected_label:

        speak(detected_label)
        last_label = detected_label

    return frame, last_label, last_alert_time


# ==================================================
# 5. WEBRTC LIVE VIDEO PROCESSOR
# ==================================================

class VisionAlertProcessor(VideoProcessorBase):

    def __init__(self):

        self.last_label = None
        self.last_alert_time = 0
        self.frame_counter = 0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        # Process every fifth frame
        self.frame_counter += 1

        if self.frame_counter % 5 == 0:

            img, self.last_label, self.last_alert_time = detect_signs(
                img,
                self.last_label,
                self.last_alert_time
            )

        return VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🚗 REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM")

option = st.sidebar.radio(
    "Go to:",
    (
        "Home",
        "Live Detection",
        "Upload Video"
    )
)


# ==================================================
# 7. HOME PAGE
# ==================================================

if option == "Home":

    st.title("🚗 REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM")

    st.subheader(
        "Road Sign Detection and Driver Assistance System"
    )

    st.write(
        """
        Welcome to REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM !

        This system uses a trained YOLOv8 model to detect
        traffic signs and provide audio alerts to drivers.
        """
    )

    st.markdown("### Features")

    st.markdown(
        """
        - 🚦 Real-time traffic sign detection.
        - 🎥 Live webcam detection.
        - 📤 Upload and analyze videos.
        - 🔊 Audio alerts for detected traffic signs.
        - 🎯 Bounding boxes and confidence scores.
        """
    )

    st.info(
        "Select Live Detection or Upload Video "
        "from the sidebar to get started."
    )


# ==================================================
# 8. LIVE DETECTION PAGE
# ==================================================

elif option == "Live Detection":

    st.title("🎥 Live Traffic Sign Detection")

    st.write(
        "Start your webcam to detect traffic signs in real time."
    )

    st.info(
        "Allow camera permission in your browser "
        "to start live detection."
    )

    webrtc_streamer(
        key="vision-alert-live",
        video_processor_factory=VisionAlertProcessor,

        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )


# ==================================================
# 9. UPLOAD VIDEO PAGE
# ==================================================

elif option == "Upload Video":

    st.title("📤 Upload and Analyze Video")

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file is not None:

        st.success(
            f"Video uploaded successfully: {uploaded_file.name}"
        )

        if st.button("Start Video Analysis"):

            video_path = None

            try:

                # Create temporary video file
                with tempfile.NamedTemporaryFile(
                    suffix=os.path.splitext(
                        uploaded_file.name
                    )[1],
                    delete=False
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    video_path = temp_file.name

                cap = cv2.VideoCapture(video_path)

                video_placeholder = st.empty()
                progress_bar = st.progress(0)

                last_label = None
                last_alert_time = 0

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                frame_counter = 0

                if not cap.isOpened():

                    st.error(
                        "Unable to open the uploaded video."
                    )

                else:

                    st.info("Video analysis started.")

                    while cap.isOpened():

                        ret, frame = cap.read()

                        if not ret:
                            break

                        frame_counter += 1

                        # Process every fifth frame
                        if frame_counter % 5 != 0:
                            continue

                        frame, last_label, last_alert_time = detect_signs(
                            frame,
                            last_label,
                            last_alert_time
                        )

                        # Convert BGR to RGB
                        frame = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        video_placeholder.image(
                            frame,
                            channels="RGB",
                            use_container_width=True
                        )

                        # Update progress
                        if total_frames > 0:

                            progress_bar.progress(
                                min(
                                    frame_counter / total_frames,
                                    1.0
                                )
                            )

                    cap.release()

                    st.success(
                        "Video analysis completed!"
                    )

            except Exception as e:

                st.error(f"Video processing error: {e}")

            finally:

                if video_path and os.path.exists(video_path):
                    os.remove(video_path)
