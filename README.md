# 📧 Email Spam Classifier

An intelligent Email Spam Classifier built using Machine Learning and Flask that detects whether an email is **Spam** or **Not Spam (Ham)**.  
The project uses Natural Language Processing (NLP) techniques along with Scikit-learn models to analyze email text and classify messages accurately.

---

## 🚀 Features

- Detects spam and non-spam emails
- Clean and responsive Flask web interface
- Machine Learning based prediction system
- NLP text preprocessing using NLTK
- Trained model saved for real-time predictions
- Easy to deploy and customize

---

## 🛠️ Technologies Used

### Backend
- Python
- Flask

### Machine Learning & Data Processing
- Scikit-learn
- Pandas
- NumPy
- NLTK
- Imbalanced-learn

### Model Saving
- Joblib

---

## 📂 Project Structure

```bash
email_spam_classifier/
│
├── app.py                 # Main Flask application
├── train_model.py         # Model training script
├── requirements.txt       # Dependencies
│
├── templates/
│   └── index.html         # Frontend interface
│
├── static/
│   └── style.css          # Custom styling
│
├── models/
│   └── saved_model_files  # Trained ML model files
│
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/email-spam-classifier.git
cd email-spam-classifier
```

---

### 2️⃣ Create Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Run the Application

```bash
python app.py
```

The application will run on:

```bash
http://127.0.0.1:5000
```

---

## 📦 Requirements

```txt
flask==2.3.3
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
joblib==1.3.2
nltk==3.8.1
imbalanced-learn==0.11.0
```

---

## 🧠 Machine Learning Workflow

1. Data Collection
2. Data Cleaning & Preprocessing
3. Text Vectorization
4. Model Training
5. Model Evaluation
6. Model Saving using Joblib
7. Real-Time Prediction using Flask

---

## 🎯 Future Improvements

- Add Deep Learning models (LSTM/BERT)
- Deploy on Render or Heroku
- Add Email API integration
- Improve UI/UX
- Multi-language spam detection

---

---

## 📸 Project Output Screenshots

### 🏠 Home Page
<img width="1922" height="841" alt="Home" src="https://github.com/user-attachments/assets/257baaaa-8903-41d1-9138-e9bf4ecf17c6" />


---

### 📧 Spam Email Detection
<img width="1922" height="1480" alt="spam" src="https://github.com/user-attachments/assets/71a0b5a8-1898-46e2-b58d-2c7c1d66620f" />


---

### ✅ Non-Spam Email Detection
<img width="1922" height="1480" alt="Ham" src="https://github.com/user-attachments/assets/147d59ee-d190-4c22-9e49-5b1ae8baf9d2" />


---

## 👨‍💻 Author

Developed by Rohaan Ahmad
