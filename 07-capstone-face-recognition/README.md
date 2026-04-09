# Capstone: Suspect Identification with Face Recognition

## Overview

A computer vision capstone project that builds a facial recognition system for suspect identification. Combines deep learning (CNNs), face detection (MTCNN), and face embedding models to identify and match individuals from images and video.

## Problem Statement

Build an end-to-end biometric identification pipeline that can detect faces in images/video, extract facial embeddings, and match them against a known database to identify suspects with high accuracy.

## Techniques Used

- Face detection with MTCNN (Multi-Task Cascaded Convolutional Networks)
- Face embedding extraction using pre-trained models
- CNN-based feature learning with TensorFlow/Keras
- Classical ML classifiers (SVM, XGBoost) on face embeddings
- PCA for embedding dimensionality reduction
- Video frame processing with OpenCV
- End-to-end pipeline from raw media to identification

## Tech Stack

`Python` `TensorFlow/Keras` `OpenCV` `face_recognition` `MTCNN` `scikit-learn` `XGBoost` `PIL` `NumPy` `Pandas` `Matplotlib`

## Key Results

- Complete face detection → embedding → classification pipeline
- Multi-model comparison on face embeddings (SVM vs XGBoost vs Neural Networks)
- Robust identification from both still images and video streams
