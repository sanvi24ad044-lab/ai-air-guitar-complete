# NEON AIR GUITAR — Real-Time AI Virtual Air Guitar

An interactive, zero-lag AI Virtual Air Guitar powered by **MediaPipe Hand Tracking**, **ONNX Runtime Web**, **Tone.js**, and **HTML5 Canvas VFX**.

## Features
- **Two-Hand Computer Vision Tracking**: Left hand shapes chords (normalized 3D landmarks); right index fingertip strums 6 physics-simulated neon strings.
- **Custom ML Chord Classifier**: Python `MLPClassifier` trained on normalized 63-feature 3D hand landmarks, exported via `skl2onnx` for sub-2ms browser inference with 5-frame temporal smoothing.
- **Studio-Grade Multi-String Guitar Audio**: Velocity-sensitive individual string triggering with Overdrive, Chorus, and Arena Reverb pedals.
- **Cyberpunk Holographic VFX**: Damped harmonic string vibrations, spark particle bursts, radial shockwaves, live FFT spectrum visualizer, and a 1-click `.webm` video + audio clip recorder.

## Quick Start

### 1. Run the Web App Immediately (Works Out-of-the-Box)
```bash
cd web-app
npm install
npm run dev
```

### 2. Train & Export Your Custom ONNX Chord Model (Optional)
```bash
cd ml-pipeline
pip install -r requirements.txt
python collect_data.py
python train_and_export.py
```
