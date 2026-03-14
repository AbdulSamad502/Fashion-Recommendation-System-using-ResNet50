import os
import cv2
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from sklearn.neighbors import NearestNeighbors

# -----------------------------
# Load embeddings
# -----------------------------
feature_list = pickle.load(open("embeddings.pkl", "rb"))
filenames = pickle.load(open("filenames.pkl", "rb"))

# -----------------------------
# Load Model
# -----------------------------
model = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))
model.trainable = False

model = tf.keras.Sequential([
    model,
    GlobalMaxPooling2D()
])

# -----------------------------
# Load Query Image
# -----------------------------
img = image.load_img("image.png", target_size=(224,224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

preprocessed_img = preprocess_input(img_array)

# -----------------------------
# Extract Features
# -----------------------------
result = model.predict(preprocessed_img).flatten()
normalized_result = result / np.linalg.norm(result)

# -----------------------------
# Nearest Neighbors Search
# -----------------------------
neighbors = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
neighbors.fit(feature_list)

distances, indices = neighbors.kneighbors([normalized_result])

print("Recommended Indexes:", indices)

# -----------------------------
# Show Images
# -----------------------------
for i in indices[0]:

    img_path = filenames[i]

    # Fix for Colab paths
    img_path = img_path.replace("/content/", "")

    if not os.path.exists(img_path):
        print("Image not found:", img_path)
        continue

    temp_img = cv2.imread(img_path)

    cv2.imshow("Recommendation", cv2.resize(temp_img, (512, 512)))
    cv2.waitKey(0)

cv2.destroyAllWindows()