import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import pyttsx3
import threading
import os
from PIL import Image

# --- 1. Voice Function ---
def speak(text):
    def voice_thread():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except:
            pass
    threading.Thread(target=voice_thread).start()

# --- 2. Dashboard UI Setup ---
st.set_page_config(page_title="City Safety AI", layout="wide")
st.title("🚨 Street Camera: Real-Time Accident Detection")

model = YOLO('yolov8n.pt') 

# --- 3. Sidebar: Selection Logic ---
st.sidebar.header("System Controls")
# Added "Image from Folder" and "Upload Image"
source = st.sidebar.radio("Select Input Source", 
                         ["Live Street Cam", "Video Upload", "Image Upload", "Data Folder Gallery"])
conf_level = st.sidebar.slider("AI Sensitivity", 0.0, 1.0, 0.25)

# --- 4. Dashboard Layout ---
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Analysis Feed")
    frame_window = st.empty() 

with col2:
    st.subheader("Emergency Alert System")
    alert_box = st.empty()
    st.write("---")
    st.write("**Recent Logs:**")
    log_box = st.empty()

# --- 5. Processing Logic ---
has_spoken = False

# --- CASE A: LIVE CAMERA ---
if source == "Live Street Cam":
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        results = model(frame, conf=conf_level)
        annotated_frame = results[0].plot()
        frame_window.image(annotated_frame, channels="BGR")
        
        # Accident Logic
        car_count = len([box for box in results[0].boxes if model.names[int(box.cls[0])] == 'car'])
        if car_count >= 3:
            alert_box.error("🆘 EMERGENCY: ACCIDENT DETECTED!")
            if not has_spoken:
                speak("Emergency. Accident detected.")
                has_spoken = True
        else:
            alert_box.success("✅ Status: Clear")
            has_spoken = False

# --- CASE B: VIDEO UPLOAD ---
elif source == "Video Upload":
    uploaded_video = st.sidebar.file_uploader("Upload Video", type=["mp4", "mov"])
    if uploaded_video:
        with open("temp_video.mp4", "wb") as f:
            f.write(uploaded_video.read())
        cap = cv2.VideoCapture("temp_video.mp4")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            results = model(frame, conf=conf_level)
            frame_window.image(results[0].plot(), channels="BGR")

# --- CASE C: IMAGE UPLOAD ---
elif source == "Image Upload":
    uploaded_img = st.sidebar.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
    if uploaded_img:
        img = Image.open(uploaded_img)
        img_array = np.array(img)
        results = model(img_array, conf=conf_level)
        frame_window.image(results[0].plot())

# --- CASE D: DATA FOLDER GALLERY (Connecting your data) ---
elif source == "Data Folder Gallery":
    folder_path = "Real time Accident/train/accident" # Your folder name
    if os.path.exists(folder_path):
        images = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        selected_img_name = st.sidebar.selectbox("Pick an image from your data:", images)
        
        full_path = os.path.join(folder_path, selected_img_name)
        img = Image.open(full_path)
        img_array = np.array(img)
        results = model(img_array, conf=conf_level)
        frame_window.image(results[0].plot())
        
        # Immediate Analysis for Image
        car_count = len([box for box in results[0].boxes if model.names[int(box.cls[0])] == 'car'])
        if car_count >= 3:
            alert_box.error(f"🆘 ACCIDENT DETECTED IN {selected_img_name}")
            speak("Emergency. Accident detected in gallery image.")
    else:
        st.error(f"Folder not found: {folder_path}")