# AI-Based-Traffic-Sign-Detection-and-Driver-Alert-System
Project Overview

This project is designed to detect traffic signs in real time using a webcam and provide audio alerts to help drivers recognize road signs while driving.

Features

Real-time traffic sign detection using a webcam.

Detection of 10 traffic sign classes.

YOLOv8-based object detection.

Voice alerts for detected traffic signs.

Streamlit interface for displaying detection results.

Technologies Used

Python

YOLOv8

OpenCV

Streamlit

PyTorch

pyttsx3

Roboflow

Model Development

YOLOv8 and YOLOv11 were trained and evaluated using the same dataset. Based on the performance comparison, YOLOv8 was selected as the final model.

System Workflow

Capture video through a webcam.

Process frames using OpenCV.

Detect traffic signs using YOLOv8.

Display detection results.

Provide audio alerts.

Privacy

The system processes webcam frames in memory and does not store video recordings.

Project Status

Completed.

Team Members

Binil John

Anisha Chaudhary

Karishma Shaik

Harmanjit
