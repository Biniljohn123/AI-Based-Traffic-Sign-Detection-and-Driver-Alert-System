import streamlit as st

#  STREAMLIT CONFIGURATION

st.set_page_config(
    page_title="REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM",
    page_icon="🚗",
    layout="wide"
)


# SIDEBAR NAVIGATION

st.sidebar.title("🚗 REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM")

option = st.sidebar.radio(
    "Go to:",
    (
        "Home",
        "Live Detection",
        "Upload Video"
    )
)


# HOME PAGE


if option == "Home":

    st.title("🚗 REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM")

    st.subheader(
        "Road Sign Detection and Driver Assistance System"
    )

    st.write(
        """
        Welcome to REAL-TIME TRAFFIC SIGN DETECTION AND DRIVER ALERT SYSTEM!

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



# LIVE DETECTION PAGE


elif option == "Live Detection":

    st.title("🎥 Live Traffic Sign Detection")

    st.write(
        "Start your webcam to detect traffic signs in real time."
    )

    st.info(
        "Allow camera permission in your browser "
        "to start live detection."
    )

    # Placeholder where the live webcam feed/stream renders
    st.empty()

# UPLOAD VIDEO PAGE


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

            video_placeholder = st.empty()
            progress_bar = st.progress(0)

            st.info("Video analysis started.")
            # Video processing and frame display go here
            st.success("Video analysis completed!")