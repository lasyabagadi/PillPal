# 💊 PillPal – Your Smart Medicine Companion

## 📌 Overview

PillPal is an AI-powered medicine verification system designed to help users identify pills from images using deep learning and computer vision. By simply uploading a pill image, users can receive an instant prediction of the pill's identity through a web application.

- ❌ No external APIs required
- ✅ Local image processing
- ✅ Local database storage

---

## 🎯 Objectives

- Identify pills from images using deep learning
- Apply transfer learning with pretrained CNN architectures
- Provide a simple, user-friendly web interface
- Create a strong foundation for advanced medicine intelligence features such as:
  - Medicine strip OCR
  - Generic medicine recommendations
  - Drug recall and ban alerts

---

## 🧠 System Architecture

```
User Uploads Pill Image
         ↓
  Flask Web Server
         ↓
  Image Preprocessing
         ↓
Deep Learning Model (CNN)
         ↓
  Pill Class Prediction
         ↓
  Result Displayed to User
```

---

## 📂 Project Structure

```
PillPal/
│
├── flask-app/
│   ├── app.py                    # Flask backend
│   ├── model/
│   │   └── pill_model.h5         # Trained CNN model
│   ├── static/
│   │   └── uploads/              # Uploaded images (local storage)
│   ├── templates/
│   │   └── index.html            # Frontend UI
│   └── pill_predictions.db       # SQLite database
│
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

- **Source:** NIH Pill Image Database (US National Library of Medicine)
- **Type:** Pill images with different shapes, colors, and imprints
- **Number of classes:** 23
- **Total images:** 552
- **Data split:** Training / Validation / Testing

The dataset is used for supervised image classification.

---

## 🔬 Data Preprocessing

- Resized images to **224×224 pixels** (standard for many image models)
- Split into train/validation/test sets
- Applied data augmentation techniques for improved model generalization

---

## 🧪 Machine Learning Models

PillPal leverages **transfer learning** using pretrained Convolutional Neural Networks:

| Model | Accuracy |
|-------|----------|
| VGG16 | ~74% |
| ResNet50 | ~4% |
| **MobileNet** | **~100%** |
| **DenseNet121** | **~100%** |
| EfficientNetV2B0 | ~4% |

✅ **MobileNet** and **DenseNet121** demonstrated the best performance and are used for pill classification.

---

## 🏋️ Model Training & Evaluation

- Used pretrained models as **feature extractors**
- Added a final classifier layer with **23 output neurons** (one per pill class)
- Used **softmax activation** for multi-class classification
- **Optimizer:** Adam
- **Loss function:** Categorical cross-entropy
- **Evaluation metrics:** Validation accuracy and loss

The models were fine-tuned on the NIH pill dataset to achieve optimal performance.

---

## 🌐 Flask Web Application

- **Flask server** to receive images from a web frontend
- Loads the trained model and returns predictions
- **SQLite database** for storing prediction history locally
- Simple and intuitive UI for uploading pill images and viewing results

---

## 🛠 Technologies Used

### 🧠 Artificial Intelligence
- Python
- TensorFlow / Keras
- Convolutional Neural Networks (CNN)
- Transfer Learning

### 🖼 Image Processing
- OpenCV
- Pillow

### 🌐 Backend
- Flask
- SQLite (local database)

### 🎨 Frontend
- HTML
- CSS
- JavaScript


---



---

**⚠️ Disclaimer:** PillPal is an educational project and should not be used as a substitute for professional medical advice. Always consult healthcare professionals for medication identification and usage.
