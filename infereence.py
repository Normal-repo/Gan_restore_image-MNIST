
import numpy as np
from PIL import Image


def preprocess_input(input_data):

    img = Image.open(input_data).convert("L")   # grayscale
    img = img.resize((28, 28))

    img = np.array(img).astype("float32") / 255.0

    # invert if background is white (VERY common)
    if img.mean() > 0.5:
        img = 1 - img

    img = np.expand_dims(img, axis=(0, -1))

    return img


def predict_image(model, input_data):

    preprocessed_data = preprocess_input(input_data)

    restored_img = model.predict(preprocessed_data)

    # remove batch + channel dims
    restored_img = restored_img[0, :, :, 0]

    return restored_img
