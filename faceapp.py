import cv2
import streamlit as st
import numpy as np

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

st.title("Webcam Face Recognition")
st.write("This app recognizes your face and labels it as **Karim**.")

# Start button
if "start" not in st.session_state:
    st.session_state.start = False

if st.button("Start Camera"):
    st.session_state.start = True

if st.session_state.start:
    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()

    stop = st.button("Stop Camera", key="stop_button")

    while st.session_state.start and not stop:
        ret, frame = cap.read()
        if not ret:
            st.warning("Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, 'Karim', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (36, 255, 12), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")

    cap.release()
    st.session_state.start = False
    st.write("Webcam stopped.")
