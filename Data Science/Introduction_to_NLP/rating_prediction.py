"""
NLP Project: Rating Prediction from Customer Reviews
Use Case: Predict star ratings based on customer feedback text

Feature: Text (customer reviews)
Label: Stars (1-5 rating)
Dataset: yelp.csv

Author: Data Science Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, f1_score)
import re
import string
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)



class RatingPrediction:
    """Complete NLP pipeline for rating prediction from reviews."""
    
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.df_original = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.vectorizer = None
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load Yelp dataset."""
        try:
            self.df = pd.read_csv(self.filepath)
            self.df_original = self.df.copy()
            
            print("="*70)
            print("✅ DATA LOADED SUCCESSFULLY")
            print("="*70)
            print(f"Dataset Shape: {self.df.shape}")
            print(f"\nColumns: {list(self.df.columns)}")
            print(f"\n📊 First 5 Reviews:")
            print(self.df.head())
            
            return True
            
        except FileNotFoundError:
            print(f"❌ File not found. Creating sample dataset...")
            self.create_sample_dataset()
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False

    
    def create_sample_dataset(self):
        """Create sample Yelp review dataset."""
        reviews = [
            ("This place is absolutely terrible! Worst service ever. Never coming back.", 1),
            ("Very disappointing experience. Food was cold and tasteless.", 1),
            ("Not good at all. Overpriced and poor quality.", 2),
            ("Below average. Expected better for the price.", 2),
            ("It's okay, nothing special. Average food and service.", 3),
            ("Decent place, but could be better. Not bad though.", 3),
            ("Pretty good! Enjoyed the food and atmosphere.", 4),
            ("Great experience! Would definitely recommend.", 4),
            ("Absolutely amazing! Best restaurant I've been to in years!", 5),
            ("Outstanding! Perfect in every way. Five stars!", 5),
            ("Horrible food and rude staff. Completely unacceptable.", 1),
            ("Terrible experience from start to finish.", 1),
            ("Mediocre at best. Wouldn't return.", 2),
            ("Not impressed. Service was slow.", 2),
            ("Average restaurant. Nothing memorable.", 3),
            ("Acceptable quality for the price paid.", 3),
            ("Good food and friendly staff. Nice place!", 4),
            ("Very satisfied with everything. Great job!", 4),
            ("Exceptional quality! Exceeded all expectations!", 5),
            ("Perfect! Absolutely love this place!", 5),
        ] * 20  # Repeat to create larger dataset
        
        self.df = pd.DataFrame(reviews, columns=['text', 'stars'])
        self.df.to_csv(self.filepath, index=False)
        print(f"✅ Sample dataset created: {self.df.shape}")

    
    def exploratory_data_analysis(self):
        """Perform EDA on text data."""
        print("\n" + "="*70)
        print("📊 EXPLORATORY DATA ANALYSIS")
        print("="*70)
        
        # 1. Rating distribution
        print("\n1. RATING DISTRIBUTION:")
        print(self.df['stars'].value_counts().sort_index())
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Rating distribution bar chart
        ax1 = axes[0, 0]
        rating_counts = self.df['stars'].value_counts().sort_index()
        ax1.bar(rating_counts.index, rating_counts.values, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Star Rating')
        ax1.set_ylabel('Count')
        ax1.set_title('Distribution of Ratings', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Text length distribution
        ax2 = axes[0, 1]
        self.df['text_length'] = self.df['text'].apply(len)
        for star in sorted(self.df['stars'].unique()):
            data = self.df[self.df['stars'] == star]['text_length']
            ax2.hist(data, bins=20, alpha=0.6, label=f'{star} stars', edgecolor='black')
        ax2.set_xlabel('Text Length (characters)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Review Length by Rating', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Word count distribution
        ax3 = axes[1, 0]
        self.df['word_count'] = self.df['text'].apply(lambda x: len(x.split()))
        for star in sorted(self.df['stars'].unique()):
            data = self.df[self.df['stars'] == star]['word_count']
            ax3.hist(data, bins=15, alpha=0.6, label=f'{star} stars', edgecolor='black')
        ax3.set_xlabel('Word Count')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Word Count by Rating', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Average metrics by rating
        ax4 = axes[1, 1]
        avg_stats = self.df.groupby('stars').agg({
            'text_length': 'mean',
            'word_count': 'mean'
        })
        x = avg_stats.index
        width = 0.35
        ax4.bar(x - width/2, avg_stats['text_length']/10, width, 
               label='Avg Text Length (/10)', color='coral')
        ax4.bar(x + width/2, avg_stats['word_count'], width,
               label='Avg Word Count', color='lightgreen')
        ax4.set_xlabel('Star Rating')
        ax4.set_ylabel('Count')
        ax4.set_title('Average Metrics by Rating', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('Data Science/Introduction_to_NLP/eda_analysis.png', 
                   dpi=300, bbox_inches='tight')
        print("\n✅ EDA plots saved")
        plt.show()
        
        # Statistics
        print("\n2. TEXT STATISTICS:")
        print(f"Average review length: {self.df['text_length'].mean():.0f} characters")
        print(f"Average word count: {self.df['word_count'].mean():.0f} words")
        print(f"\nBy Rating:")
        print(self.df.groupby('stars')[['text_length', 'word_count']].mean())

    
    def text_preprocessing(self, text):
        """Clean and preprocess text data."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def prepare_data(self):
        """Prepare data for modeling."""
        print("\n" + "="*70)
        print("🔧 DATA PREPARATION")
        print("="*70)
        
        # Preprocess text
        print("\n1. TEXT PREPROCESSING:")
        print("   - Converting to lowercase")
        print("   - Removing punctuation")
        print("   - Removing extra whitespace")
        
        self.df['cleaned_text'] = self.df['text'].apply(self.text_preprocessing)
        
        print(f"\n📊 Example:")
        print(f"Original: {self.df['text'].iloc[0]}")
        print(f"Cleaned:  {self.df['cleaned_text'].iloc[0]}")
        
        # Split data
        X = self.df['cleaned_text']
        y = self.df['stars']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n2. TRAIN-TEST SPLIT:")
        print(f"   Training samples: {len(self.X_train)}")
        print(f"   Testing samples: {len(self.X_test)}")
        
        # Vectorization - TF-IDF
        print(f"\n3. TEXT VECTORIZATION (TF-IDF):")
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.X_train_vectorized = self.vectorizer.fit_transform(self.X_train)
        self.X_test_vectorized = self.vectorizer.transform(self.X_test)
        
        print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        print(f"   Feature matrix shape: {self.X_train_vectorized.shape}")
        
        # Show top features
        feature_names = self.vectorizer.get_feature_names_out()
        print(f"\n   Sample features: {list(feature_names[:10])}")
        
        print("\n✅ Data preparation completed!")

    
    def build_models(self):
        """Build multiple classification models."""
        print("\n" + "="*70)
        print("🤖 BUILDING MODELS")
        print("="*70)
        
        # 1. Multinomial Naive Bayes
        print("\n1. MULTINOMIAL NAIVE BAYES:")
        nb_model = MultinomialNB()
        nb_model.fit(self.X_train_vectorized, self.y_train)
        self.models['Naive Bayes'] = nb_model
        print("   ✅ Trained successfully")
        
        # 2. Logistic Regression
        print("\n2. LOGISTIC REGRESSION:")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(self.X_train_vectorized, self.y_train)
        self.models['Logistic Regression'] = lr_model
        print("   ✅ Trained successfully")
        
        # 3. Random Forest
        print("\n3. RANDOM FOREST:")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(self.X_train_vectorized, self.y_train)
        self.models['Random Forest'] = rf_model
        print("   ✅ Trained successfully")
        
        print("\n✅ All models built successfully!")

    
    def evaluate_models(self):
        """Evaluate all models."""
        print("\n" + "="*70)
        print("📊 MODEL EVALUATION")
        print("="*70)
        
        for model_name, model in self.models.items():
            print(f"\n{'='*70}")
            print(f"{model_name.upper()}")
            print(f"{'='*70}")
            
            # Predictions
            y_pred = model.predict(self.X_test_vectorized)
            
            # Metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            print(f"\nAccuracy: {accuracy:.4f}")
            print(f"F1-Score: {f1:.4f}")
            
            # Classification report
            print(f"\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Store results
            self.results[model_name] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'predictions': y_pred,
                'confusion_matrix': cm
            }

    
    def visualize_results(self):
        """Visualize model performance."""
        print("\n" + "="*70)
        print("📊 VISUALIZING RESULTS")
        print("="*70)
        
        fig = plt.figure(figsize=(18, 12))
        
        # Confusion matrices
        for idx, (model_name, results) in enumerate(self.results.items()):
            ax = plt.subplot(2, 3, idx + 1)
            sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                       cmap='Blues', cbar=False, ax=ax)
            ax.set_title(f'{model_name}\nConfusion Matrix', fontweight='bold')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
        
        # Accuracy comparison
        ax4 = plt.subplot(2, 3, 4)
        models = list(self.results.keys())
        accuracies = [self.results[m]['accuracy'] for m in models]
        bars = ax4.bar(models, accuracies, color=['skyblue', 'lightgreen', 'coral'])
        ax4.set_ylabel('Accuracy')
        ax4.set_title('Model Accuracy Comparison', fontweight='bold')
        ax4.set_ylim([0, 1])
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # F1-Score comparison
        ax5 = plt.subplot(2, 3, 5)
        f1_scores = [self.results[m]['f1_score'] for m in models]
        bars = ax5.bar(models, f1_scores, color=['skyblue', 'lightgreen', 'coral'])
        ax5.set_ylabel('F1-Score')
        ax5.set_title('Model F1-Score Comparison', fontweight='bold')
        ax5.set_ylim([0, 1])
        ax5.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('Data Science/Introduction_to_NLP/model_comparison.png',
                   dpi=300, bbox_inches='tight')
        print("✅ Visualizations saved")
        plt.show()

    
    def find_best_model(self):
        """Identify the best performing model."""
        print("\n" + "="*70)
        print("🏆 BEST MODEL SELECTION")
        print("="*70)
        
        comparison = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Accuracy': [self.results[m]['accuracy'] for m in self.results.keys()],
            'F1-Score': [self.results[m]['f1_score'] for m in self.results.keys()]
        })
        
        print("\n📊 MODEL COMPARISON:")
        print(comparison.to_string(index=False))
        
        best_model = comparison.loc[comparison['Accuracy'].idxmax(), 'Model']
        best_accuracy = comparison['Accuracy'].max()
        
        print(f"\n🏆 BEST MODEL: {best_model}")
        print(f"   Accuracy: {best_accuracy:.4f}")
        
        return best_model
    
    def predict_rating(self, review_text):
        """Predict rating for new review."""
        # Get best model
        best_model_name = self.find_best_model()
        best_model = self.models[best_model_name]
        
        # Preprocess
        cleaned = self.text_preprocessing(review_text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([cleaned])
        
        # Predict
        prediction = best_model.predict(vectorized)[0]
        
        print("\n" + "="*70)
        print("🎯 RATING PREDICTION")
        print("="*70)
        print(f"\nReview: {review_text}")
        print(f"Predicted Rating: {prediction} stars")
        print("="*70)
        
        return prediction

    
    def run_complete_pipeline(self):
        """Execute complete NLP pipeline."""
        print("\n" + "📝 "*25)
        print("RATING PREDICTION: NLP TEXT CLASSIFICATION")
        print("📝 "*25)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: EDA
        self.exploratory_data_analysis()
        
        # Step 3: Prepare data
        self.prepare_data()
        
        # Step 4: Build models
        self.build_models()
        
        # Step 5: Evaluate models
        self.evaluate_models()
        
        # Step 6: Visualize results
        self.visualize_results()
        
        # Step 7: Find best model
        best_model = self.find_best_model()
        
        # Step 8: Example predictions
        print("\n" + "="*70)
        print("📝 EXAMPLE PREDICTIONS")
        print("="*70)
        
        test_reviews = [
            "This place is absolutely amazing! Best food ever!",
            "Terrible service and disgusting food. Never again!",
            "It's okay, nothing special but acceptable."
        ]
        
        for review in test_reviews:
            self.predict_rating(review)
        
        print("\n" + "✅ "*25)
        print("NLP RATING PREDICTION COMPLETED!")
        print("✅ "*25 + "\n")
        
        return True


def main():
    """Main function to run rating prediction pipeline."""
    filepath = 'Data Science/Introduction_to_NLP/yelp.csv'
    
    rating_model = RatingPrediction(filepath)
    rating_model.run_complete_pipeline()


if __name__ == "__main__":
    main()
