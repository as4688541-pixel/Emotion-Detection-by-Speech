import streamlit as st
import numpy as np
import sounddevice as sd
import wavio
import librosa
from tensorflow.keras.models import load_model
import tempfile
import os

model = load_model("emotion_datasets.keras")


emotion_labels = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']


def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)  
    return mfcc_scaled


def predict_emotion(file_path):
    features = extract_features(file_path)        
    features = np.expand_dims(features, axis=0)     
    features = np.expand_dims(features, axis=1)     
    prediction = model.predict(features)
    emotion = emotion_labels[np.argmax(prediction)]
    return emotion

st.title("🎵 Speech Emotion Recognition App")
st.write("Upload an audio file or record your voice to detect the emotion.")


uploaded_file = st.file_uploader("📂 Upload an audio file (.wav)", type=["wav"])
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    st.audio(tmp_path, format='audio/wav')
    emotion = predict_emotion(tmp_path)
    st.success(f"Predicted Emotion: **{emotion}**")

st.subheader("🎙️ Record your voice")
duration = st.slider("Recording duration (seconds)", 2, 10, 4)

if st.button("Start Recording"):
    st.info("🎙️ Recording... Please speak now!")
    fs = 44100  
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    wav_path = "recorded_audio.wav"
    wavio.write(wav_path, audio, fs, sampwidth=2)
    st.success("✅ Recording complete!")
    st.audio(wav_path, format='audio/wav')

    emotion = predict_emotion(wav_path)
    st.success(f"Predicted Emotion: **{emotion}**")