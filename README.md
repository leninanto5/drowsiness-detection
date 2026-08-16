# Real-Time Driver Drowsiness Detection Using CNN and Computer Vision

A deep learning project that detects driver drowsiness in real time using a webcam feed, 
facial landmark detection, and a CNN classifier trained to distinguish alert (open eyes) 
vs. drowsy (closed eyes) states.

## Features
- Real-time webcam-based eye state detection
- CNN model trained on labeled eye-state image data
- Audio + on-screen alert when drowsiness is detected

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- MediaPipe (facial landmark detection)

## Setup
1. Clone this repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `.\venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Download the dataset (see below) and place it in a `data/` folder
6. Train the model: `python train_model.py`
7. Run detection: `python detect_drowsiness.py`

## Dataset
This project uses a driver drowsiness eye-state dataset (awake/sleepy classes) from Kaggle.
Dataset not included in this repo — download separately and place in `data/train`, `data/val`, `data/test`.

## Model
A CNN with 3 convolutional blocks trained on grayscale 64x64 eye images, saved as `model.h5`.