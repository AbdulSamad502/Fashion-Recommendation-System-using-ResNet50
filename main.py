import os
import pickle
import numpy as np
import cv2
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.models import Sequential

# ----------------------------
# GPU memory optimization
# ----------------------------
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except:
        pass

# ----------------------------
# Load Pretrained Model
# ----------------------------
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

model = Sequential([
    base_model,
    GlobalMaxPooling2D()
])

print("Model Loaded")

# ----------------------------
# Get Image Paths
# ----------------------------
image_folder = "images"

filenames = [
    os.path.join(image_folder, file)
    for file in os.listdir(image_folder)
]

print("Total images:", len(filenames))

# ----------------------------
# Batch Processing
# ----------------------------
batch_size = 128
feature_list = []

for i in tqdm(range(0, len(filenames), batch_size)):

    batch_paths = filenames[i:i + batch_size]
    batch_images = []

    for path in batch_paths:

        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        batch_images.append(img)

    batch_images = np.array(batch_images)

    batch_images = preprocess_input(batch_images)

    # Fast prediction
    features = model(batch_images, training=False).numpy()

    # Normalize embeddings
    for f in features:
        feature_list.append(f / np.linalg.norm(f))

# ----------------------------
# Save Results
# ----------------------------
pickle.dump(feature_list, open("embeddings.pkl", "wb"))
pickle.dump(filenames, open("filenames.pkl", "wb"))

print("Embeddings saved successfully!")