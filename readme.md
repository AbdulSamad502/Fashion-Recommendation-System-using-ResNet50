# 👕 Fashion Recommendation System

A Content-Based Fashion Recommendation System that suggests visually similar clothing items using Deep Learning.

The system extracts image features using **ResNet50** and finds similar fashion products using **Nearest Neighbors similarity search**. A simple **Streamlit web interface** allows users to upload an image and receive recommendations.

---

## 🚀 Features

- Upload a clothing image
- Extract deep features using ResNet50
- Find visually similar fashion products
- Display top 5 recommendations
- Interactive UI using Streamlit

---

## 🧠 Tech Stack

- Python
- TensorFlow / Keras
- ResNet50
- Scikit-learn
- Streamlit
- NumPy
- OpenCV
- Pillow

---

## 📂 Project Structure
fashion-recommendation-system/
│
├── app.py
├── test.py
│
├── embeddings.pkl
├── filenames.pkl
│
├── uploads/
├── images/
│
├── requirements.txt
├── README.md
└── .gitignore


---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/fashion-recommendation-system.git
cd fashion-recommendation-system
pip install -r requirements.txt
▶️ Run the Application
streamlit run app.py

Open in browser:

http://localhost:8501