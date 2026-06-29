import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("mask_detector_model.h5")

st.title("Face Mask Detection")

st.write("Upload an image to detect whether a person is wearing a mask.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = np.array(image)

    img = cv2.resize(img, (128, 128))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    score = prediction[0][0]

    st.write(f"Prediction Score: {score:.4f}")

    if score > 0.5:
        st.error("Without Mask")
    else:
        st.success("With Mask")