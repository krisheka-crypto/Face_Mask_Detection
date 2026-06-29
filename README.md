# Face Mask Detection using CNN

## Overview

This project implements a Face Mask Detection system using a Convolutional Neural Network (CNN). The model classifies images into two categories:

* With Mask
* Without Mask

The trained model is deployed using Streamlit, allowing users to upload images and receive real-time predictions.

---

## Features

* Image classification using CNN
* Binary classification: Mask / No Mask
* Image preprocessing and normalization
* Model training using TensorFlow and Keras
* Real-time prediction using Streamlit
* User-friendly web interface

---

## Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Streamlit
* Pillow

---

## Dataset Structure

```
dataset/
│
├── train/
│   ├── with_mask/
│   └── without_mask/
│
└── test/
    ├── with_mask/
    └── without_mask/
```

---

## Model Architecture

* Conv2D (32 filters)
* MaxPooling2D
* Conv2D (64 filters)
* MaxPooling2D
* Conv2D (128 filters)
* MaxPooling2D
* Flatten Layer
* Dense Layer (128 neurons)
* Dropout Layer (0.5)
* Output Layer (Sigmoid)

---

## Workflow

1. Load the image dataset.
2. Resize images to 128 × 128 pixels.
3. Normalize pixel values.
4. Train the CNN model.
5. Save the trained model.
6. Predict mask usage on new images.
7. Deploy the model using Streamlit.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/krisheka-crypto/Face_Mask_Detection.git
cd Face_Mask_Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training the Model

```bash
python train.py
```

This generates:

```
mask_detector_model.h5
```

---

## Prediction

```bash
python predict.py
```

The script predicts whether the input image contains a person wearing a mask.

---

## Running the Streamlit App

```bash
streamlit run app.py
```

Open:

```
http://localhost:8501
```

Upload an image to get the prediction.

---

## Results

The model successfully classifies:

* Faces with masks
* Faces without masks

The prediction output includes both the class label and confidence score.

<img width="1600" height="849" alt="image" src="https://github.com/user-attachments/assets/05e4ba7e-858b-45ba-927d-be82190d61b5" />

<img width="1600" height="880" alt="image" src="https://github.com/user-attachments/assets/1ef95c22-8a5b-4642-80d6-25b91e8919a6" />

<img width="1600" height="885" alt="image" src="https://github.com/user-attachments/assets/d1ee5848-3c61-4231-bd6f-9fff29b8f887" />

---

## Future Improvements

* Face detection using OpenCV
* Real-time webcam detection
* Mobile deployment
* Transfer learning using MobileNetV2
* Improved accuracy with larger datasets

---

## Learning Outcomes

This project helped in understanding:

* Convolutional Neural Networks
* Image preprocessing
* Binary image classification
* Model deployment
* Streamlit application development
* Deep learning workflows

---

## Author

Krisheka

Electronics and Communication Engineering
SRM Institute of Science and Technology
