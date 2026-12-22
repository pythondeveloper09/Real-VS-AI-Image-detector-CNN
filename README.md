# Real vs. AI-Generated Image Detector (CNN)

A deep learning web application that classifies images as **REAL** or **FAKE (AI-generated)** using a custom Convolutional Neural Network (CNN) built with TensorFlow/Keras and deployed with Streamlit.

---

## Project Overview

With the rapid rise of generative AI, distinguishing real photographs from synthetic images has become increasingly challenging. This project trains a lightweight, custom CNN from scratch on 120,000 images (`32x32` RGB) to detect subtle visual artifacts that separate AI-generated images from real ones, achieving **94.85% accuracy** on 20,000 unseen test images.

### Key Features
- **Custom CNN Architecture:** 3-block Convolutional Neural Network with Batch Normalization, MaxPooling, and Dropout for regularization.
- **Optimized Data Pipeline:** Uses `tf.data` with `.cache()`, `.shuffle()`, and `.prefetch(tf.data.AUTOTUNE)` for fast training.
- **Automated Training Controls:** Implements `ModelCheckpoint` (saves the best model based on validation accuracy) and `EarlyStopping` (restores best weights to prevent overfitting).
- **Interactive Streamlit Web App:** Upload `.jpg`, `.jpeg`, `.png`, or `.webp` images for instant predictions with class probability bars.

---

## Dataset Structure

The model is trained on a binary image classification dataset (`FAKE` vs. `REAL`) with the following split:

| Split | Number of Images | Image Size | Classes |
| :--- | :---: | :---: | :--- |
| **Training** | 80,000 | 32 × 32 × 3 | `FAKE` (0), `REAL` (1) |
| **Validation** | 20,000 | 32 × 32 × 3 | `FAKE` (0), `REAL` (1) |
| **Test (Unseen)** | 20,000 | 32 × 32 × 3 | `FAKE` (0), `REAL` (1) |

Expected local directory structure (ignored by Git via `.gitignore`):
```text
RealVsFake_dataset/
├── train/
│   ├── FAKE/
│   └── REAL/
└── test/
    ├── FAKE/
    └── REAL/
