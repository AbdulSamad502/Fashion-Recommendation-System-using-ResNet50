import os
import pickle
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D

# -------------------------------
# Create upload folder
# -------------------------------
os.makedirs("uploads", exist_ok=True)

# -------------------------------
# Load embeddings and filenames
# -------------------------------
feature_list = pickle.load(open("embeddings.pkl", "rb"))
filenames = pickle.load(open("filenames.pkl", "rb"))

# Fix Colab paths
filenames = [os.path.join("images", os.path.basename(file)) for file in filenames]

# -------------------------------
# Load Model
# -------------------------------
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    GlobalMaxPooling2D()
])

# -------------------------------
# Streamlit Title
# -------------------------------
st.title("👕 Fashion Recommendation System")

# -------------------------------
# Save Uploaded File
# -------------------------------
def save_uploaded_file(uploaded_file):
    try:
        file_path = os.path.join("uploads", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    except:
        return None


# -------------------------------
# Feature Extraction
# -------------------------------
def feature_extraction(img_path, model):

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    preprocessed_img = preprocess_input(img_array)

    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / np.linalg.norm(result)

    return normalized_result


# -------------------------------
# Recommendation Function
# -------------------------------
def recommend(features, feature_list):

    neighbors = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
    neighbors.fit(feature_list)

    distances, indices = neighbors.kneighbors([features])

    return indices


# -------------------------------
# Upload Image
# -------------------------------
uploaded_file = st.file_uploader("Upload an Image")

if uploaded_file is not None:

    file_path = save_uploaded_file(uploaded_file)

    if file_path is not None:

        # Display uploaded image
        display_image = Image.open(uploaded_file)
        st.image(display_image, caption="Uploaded Image", use_container_width=True)

        # Extract features
        features = feature_extraction(file_path, model)

        # Get recommendations
        indices = recommend(features, feature_list)

        st.subheader("Recommended Products")

        # Display recommendations
        cols = st.columns(5)

        for i in range(5):

            img_path = filenames[indices[0][i]]

            if os.path.exists(img_path):
                cols[i].image(img_path)

            else:
                cols[i].write("Image not found")

    else:
        st.error("Error saving file")