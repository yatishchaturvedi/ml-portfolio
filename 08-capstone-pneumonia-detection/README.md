# Capstone: Pneumonia Detection from Chest X-Rays

## Overview

A medical imaging capstone project that builds an automated system for detecting and localizing pneumonia from chest X-ray images. Combines multiple deep learning approaches — classification, object detection, and semantic segmentation — for comprehensive diagnosis support.

## Problem Statement

Develop a computer vision pipeline that can classify chest radiographs as pneumonia-positive or normal, and precisely locate lung opacity regions in positive cases. The system uses the RSNA Pneumonia Detection Challenge dataset with DICOM medical images.

## Techniques Used

- **Classification:** Transfer learning with VGG-16, DenseNet-201, InceptionNet, ResNet-50
- **Object Detection:** YOLOv8 for locating pneumonia evidence in X-rays
- **Semantic Segmentation:** MobileNet-UNet for binary lung opacity segmentation
- **Region-based:** Selective Search segmentation
- DICOM medical image preprocessing
- Data augmentation for medical imaging
- Multi-model comparison and ensemble strategies

## Tech Stack

`Python` `TensorFlow/Keras` `YOLOv8 (Ultralytics)` `OpenCV` `PyDICOM` `MobileNetV2` `scikit-learn` `Pandas` `NumPy` `Matplotlib` `Seaborn`

## Key Results

- Multi-architecture comparison for pneumonia classification
- Object detection model for precise localization of lung opacities
- Segmentation-based approach for pixel-level pneumonia region identification
- End-to-end pipeline from raw DICOM images to diagnosis prediction

## Files

- `capstone_pneumonia_detection.ipynb` — Full analysis notebook
- `Pneumonia_Detection_Report.pdf` — Detailed project report
