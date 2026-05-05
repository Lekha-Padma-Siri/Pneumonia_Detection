🩺 Pneumonia Detection (X-Ray Classification)

Pneumonia Detection is an AI-powered web application that analyzes chest X-ray images to classify them into Bacterial Pneumonia, Viral Pneumonia, or Normal. It leverages deep learning (DenseNet121) for automated diagnosis support and provides confidence scores and severity indication through an intuitive web interface.

🚀 Features

✔️ Image Upload & Preview – Allows users to upload chest X-ray images directly from the browser. ✔️ AI Prediction – Classifies X-rays into Normal, Bacterial, or Viral Pneumonia. ✔️ Confidence Score – Displays prediction probability in a clean UI. ✔️ Severity Level – Provides a simple severity indication based on confidence. ✔️ Probability Visualization – Shows class probabilities using progress bars. ✔️ Responsive Frontend – Modern UI using HTML/CSS/JS.

🧩 Pages & Workflow 📷 Image Upload

Upload chest X-ray (JPG / JPEG / PNG)

Preview before analysis

🔍 AI Analysis Dashboard

Displays: • Diagnosis • Confidence Score (%) • Severity Level (Low / Moderate / High / None) • Probabilities for all 3 classes

🧠 Machine Learning Overview

Model: DenseNet121 (Transfer Learning) Task: Multi-class image classification Classes:

Bacterial Pneumonia Viral Pneumonia Normal (Healthy) Dataset: Chest X-ray (supervised learning)

Accuracy: ~86% (can vary based on dataset & training setup)

🛠 Technologies Used Machine Learning / Deep Learning TensorFlow / Keras NumPy

Web Application

Frontend: HTML5, CSS3, JavaScript Backend (if applicable): Flask (for model serving) Development Tools Jupyter Notebook (model training) VS Code (app development)

💡 Key Highlights

🔍 AI-based analysis of medical X-ray images 📊 Confidence visualization for predictions 🧠 Transfer learning for improved accuracy 🩺 Simple severity indicator for user understanding ⚙️ Lightweight and easy to use UI

🔮 Future Enhancements

🚑 Real medical severity scoring system 📈 Add Grad-CAM heatmap visualization for explainability 🌐 Deploy as cloud web service (AWS / Render / HuggingFace) 🩻 Support CT-scan images and more diseases 📱 Mobile app version for accessibility
