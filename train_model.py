import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import zipfile
import os

# Download NLTK data
nltk.download('stopwords')
nltk.download('punkt')

class EmailClassifier:
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """Clean and preprocess email text"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            # Remove special characters and digits
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            # Remove extra whitespace
            text = ' '.join(text.split())
            # Remove stopwords and stem
            words = text.split()
            words = [self.stemmer.stem(word) for word in words if word not in self.stop_words]
            return ' '.join(words)
        return ''
    
    def load_and_prepare_data(self, file_path):
        """Load dataset from CSV file (not zip since you have the CSV)"""
        print(f"Loading dataset from: {file_path}")
        
        # Load the CSV file directly (since you have the extracted CSV)
        df = pd.read_csv(file_path, encoding='latin1')
        
        # Your dataset has columns: 'v1' (label) and 'v2' (message)
        # Other empty columns can be ignored
        
        print(f"Available columns: {df.columns.tolist()}")
        
        # Use v1 as label column and v2 as text column
        text_column = 'v2'
        label_column = 'v1'
        
        print(f"Using text column: {text_column}")
        print(f"Using label column: {label_column}")
        
        # Drop rows with missing values
        df = df.dropna(subset=[text_column, label_column])
        
        # Convert labels to binary (spam=1, ham=0)
        df['label_binary'] = df[label_column].apply(
            lambda x: 1 if str(x).lower() == 'spam' else 0
        )
        
        print(f"Label distribution:")
        print(f"  Ham: {(df['label_binary'] == 0).sum()}")
        print(f"  Spam: {(df['label_binary'] == 1).sum()}")
        
        # Clean text
        print("Cleaning text messages...")
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove empty texts
        df = df[df['cleaned_text'] != '']
        
        return df['cleaned_text'].values, df['label_binary'].values
    
    def train(self, X, y):
        """Train the classifier"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train classifier
        self.classifier = MultinomialNB(alpha=0.5)
        self.classifier.fit(X_train_tfidf, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"MODEL PERFORMANCE")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"True Ham -> Predicted Ham: {cm[0][0]}")
        print(f"True Ham -> Predicted Spam: {cm[0][1]}")
        print(f"True Spam -> Predicted Ham: {cm[1][0]}")
        print(f"True Spam -> Predicted Spam: {cm[1][1]}")
        
        return accuracy
    
    def predict(self, email_text):
        """Predict if email is spam or ham with probability"""
        # Clean the email text
        cleaned = self.clean_text(email_text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([cleaned])
        
        # Get prediction and probability
        prediction = self.classifier.predict(vectorized)[0]
        probabilities = self.classifier.predict_proba(vectorized)[0]
        
        # probabilities[0] = probability of ham, probabilities[1] = probability of spam
        ham_prob = probabilities[0]
        spam_prob = probabilities[1]
        
        return {
            'is_spam': bool(prediction),
            'spam_probability': float(spam_prob),
            'ham_probability': float(ham_prob),
            'prediction': 'SPAM' if prediction == 1 else 'HAM'
        }
    
    def save_model(self, model_path='models/spam_classifier.pkl'):
        """Save the trained model"""
        os.makedirs('models', exist_ok=True)
        joblib.dump({
            'classifier': self.classifier,
            'vectorizer': self.vectorizer
        }, model_path)
        print(f"\n✅ Model saved to {model_path}")
    
    def load_model(self, model_path='models/spam_classifier.pkl'):
        """Load a trained model"""
        data = joblib.load(model_path)
        self.classifier = data['classifier']
        self.vectorizer = data['vectorizer']
        print(f"✅ Model loaded from {model_path}")

def main():
    # Path to your CSV file (not zip, since you already extracted it)
    print("\n" + "="*50)
    print("SPAM EMAIL CLASSIFIER - TRAINING MODULE")
    print("="*50)
    
    # The CSV file is in your current directory
    csv_path = "spam.csv"  # Your file name
    
    if not os.path.exists(csv_path):
        print(f"\n❌ File not found: {csv_path}")
        print("\nMake sure 'spam.csv' is in the same directory as this script!")
        return
    
    print(f"\n📁 Found dataset: {csv_path}")
    
    classifier = EmailClassifier()
    
    try:
        # Load and prepare data
        X, y = classifier.load_and_prepare_data(csv_path)
        print(f"\n📊 Loaded {len(X)} messages")
        print(f"📈 Spam ratio: {sum(y)/len(y)*100:.2f}%")
        
        # Train model
        print("\n🔄 Training model...")
        accuracy = classifier.train(X, y)
        
        # Save the model
        classifier.save_model()
        
        print(f"\n{'='*50}")
        print("✅ TRAINING COMPLETE!")
        print(f"✅ Final model accuracy: {accuracy * 100:.2f}%")
        print(f"{'='*50}")
        
        # Test with a few examples
        print("\n📝 Quick Test with Examples:")
        test_examples = [
            ("WINNER!! You have won a free iPhone! Call now!", "Should be SPAM"),
            ("Hey, are we still meeting for lunch tomorrow?", "Should be HAM"),
            ("URGENT! Your account has been compromised. Verify now!", "Should be SPAM"),
            ("Thanks for the meeting yesterday. I'll send the report.", "Should be HAM")
        ]
        
        for text, expected in test_examples:
            result = classifier.predict(text)
            print(f"\n  Text: {text[:50]}...")
            print(f"  Prediction: {result['prediction']} ({expected})")
            print(f"  Confidence: {max(result['spam_probability'], result['ham_probability'])*100:.1f}%")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()