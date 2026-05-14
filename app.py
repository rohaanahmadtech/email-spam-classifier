from flask import Flask, render_template, request, jsonify
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os

# Download NLTK data
nltk.download('stopwords', quiet=True)
app = Flask(__name__)

class EmailClassifierInterface:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.classifier = None
        self.vectorizer = None
        self.load_model()
    
    def clean_text(self, text):
        """Clean and preprocess email text"""
        if isinstance(text, str):
            text = text.lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            text = ' '.join(text.split())
            words = text.split()
            words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
            return ' '.join(words)
        return ''
    
    def load_model(self):
        """Load the trained model"""
        model_path = 'models/spam_classifier.pkl'
        if os.path.exists(model_path):
            try:
                data = joblib.load(model_path)
                self.classifier = data['classifier']
                self.vectorizer = data['vectorizer']
                print("Model loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        else:
            print("No trained model found. Please run train_model.py first")
            return False
    
    def predict(self, email_text):
        """Predict spam probability"""
        if self.classifier is None or self.vectorizer is None:
            return None
        
        cleaned = self.clean_text(email_text)
        if not cleaned:
            return {'is_spam': False, 'spam_probability': 0.0, 'ham_probability': 1.0, 'prediction': 'HAM'}
        
        vectorized = self.vectorizer.transform([cleaned])
        probabilities = self.classifier.predict_proba(vectorized)[0]
        
        return {
            'is_spam': bool(self.classifier.predict(vectorized)[0]),
            'spam_probability': float(probabilities[1]),
            'ham_probability': float(probabilities[0]),
            'prediction': 'SPAM' if probabilities[1] > 0.5 else 'HAM'
        }

# Initialize classifier
classifier = EmailClassifierInterface()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        email_text = data.get('email', '')
        
        if not email_text:
            return jsonify({'error': 'No email text provided'}), 400
        
        result = classifier.predict(email_text)
        
        if result is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    model_loaded = classifier.classifier is not None
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'message': 'Model loaded successfully' if model_loaded else 'Model not loaded'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)