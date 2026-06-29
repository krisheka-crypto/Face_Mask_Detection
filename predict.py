import cv2
import numpy as np
from tensorflow.keras.models import load_model


model = load_model("mask_detector_model.h5")


img = cv2.imread("test.jpg")

if img is None:
    print("Image not found!")
    exit()


img = cv2.resize(img, (128, 128))


img = img / 255.0


img = np.expand_dims(img, axis=0)


prediction = model.predict(img)

score = prediction[0][0]

print("Prediction Score:", score)

if score > 0.5:
    print("Without Mask")
else:
    print("With Mask")