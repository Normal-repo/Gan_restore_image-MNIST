import streamlit as st 
import tensorflow as tf
from infereence import predict_image
import numpy as np
from PIL import Image, ImageOps

def load_model(model_path):
    """Load a pre-trained TensorFlow model from the specified path."""
    model = tf.keras.models.load_model(model_path)
    return model

model=load_model("generator.h5")


st.title("🧠 MNIST GAN Image Restorer")

uploaded=st.file_uploader("upload a noisy image", type=["png", "jpg", "jpeg"]  )

if uploaded:

    prediction = predict_image(model,uploaded)

    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded, caption="Uploaded Image")

    with col2:
        st.image(prediction, caption="Restored Digit", clamp=True)