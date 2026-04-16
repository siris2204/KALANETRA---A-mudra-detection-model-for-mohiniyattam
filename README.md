# Mohiniyattam Mudra Recognition

This repository contains a simple hand gesture recognition project for Mohiniyattam mudras using MediaPipe and OpenCV.

## Overview

- `webcam_app.py`: Real-time webcam demo for recognizing hand gestures.
- `classifier.py`: Feature extraction and nearest-neighbor prediction logic.
- `extract_landmarks.py`: Landmark extraction helper using MediaPipe.
- `train.csv`, `val.csv`: Dataset files used for training and validation.
- `hand signs/`: Folder containing labeled hand sign images for each mudra.

## Requirements

- Python 3.10 (recommended)
- OpenCV
- MediaPipe
- NumPy

## Recommended Setup

1. Create and activate a virtual environment:

```powershell
cd E:\Major_Project_Siri\Major_Project_Siri
python -m venv venv
venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install opencv-python numpy mediapipe==0.10.5
```

> Note: `webcam_app.py` currently expects `mediapipe` to support `mp.solutions`, so `mediapipe==0.10.5` is the compatible version.

## Run the Webcam App

```powershell
python webcam_app.py
```

- A window titled `Mohiniyattam Mudra Recognition` will open.
- Press `q` to quit.

## Project Notes

- `webcam_app.py` loads `train.csv` on startup.
- `classifier.py` converts hand landmark coordinates into normalized distance and angle features.
- Predictions are made using the nearest training sample and a simple confidence score.

## Troubleshooting

- If `cv2` or `mediapipe` fails to import, verify the active Python interpreter and installed packages.
- If MediaPipe imports but `mp.solutions` is missing, install `mediapipe==0.10.5`.
- Ensure the webcam is available and not used by another application.

## Files of Interest

- `webcam_app.py`
- `classifier.py`
- `train.csv`
- `val.csv`
- `hand signs/`

---

Feel free to expand this README with training instructions, dataset preparation, or evaluation details as the project evolves.
