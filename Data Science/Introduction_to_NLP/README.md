# Rating Prediction using NLP

Text classification project to predict star ratings from customer reviews using Natural Language Processing.

## Overview
Build and compare multiple NLP models to predict Yelp star ratings (1-5) based on customer review text.

## Dataset
**yelp.csv** - Yelp Customer Reviews
- **Feature**: Text (customer reviews)
- **Label**: Stars (1-5 rating scale)
- **Source**: Kaggle

## Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage
```bash
python rating_prediction.py
```

## Pipeline Stages

### 1. Load Data
- Read Yelp reviews CSV
- Create sample dataset if file missing
- Display structure and samples

### 2. Exploratory Data Analysis
- Rating distribution analysis
- Review length patterns
- Word count statistics
- Metrics by rating level

### 3. Text Preprocessing
- Convert to lowercase
- Remove punctuation
- Remove extra whitespace
- Clean special characters

### 4. Data Preparation
- Train-test split (80/20 stratified)
- TF-IDF vectorization
- Feature extraction (1000 features, bigrams)

### 5. Model Building
Three classification models:
- **Multinomial Naive Bayes**: Probabilistic classifier
- **Logistic Regression**: Linear classifier
- **Random Forest**: Ensemble method

### 6. Model Evaluation
Metrics for each model:
- Accuracy
- F1-Score (weighted)
- Classification Report
- Confusion Matrix

### 7. Model Comparison
- Visual comparison charts
- Best model selection
- Performance analysis

### 8. Prediction
- Predict ratings for new reviews
- Use best performing model

## NLP Concepts

### TF-IDF (Term Frequency-Inverse Document Frequency)
Weighs words by importance:
- **TF**: How often word appears in document
- **IDF**: How rare word is across all documents
- **TF-IDF**: TF × IDF

### N-grams
Sequences of words:
- **Unigrams**: Single words ("great")
- **Bigrams**: Two-word phrases ("great food")
- **Captures context** and word combinations

### Vectorization
Convert text to numbers:
```
"Great food" → [0.0, 0.5, 0.3, 0.8, ...]
```

## Models Explained

### Multinomial Naive Bayes
- **Type**: Probabilistic
- **Assumption**: Features are independent
- **Good for**: Text classification
- **Speed**: Very fast
- **Typical accuracy**: 70-85%

### Logistic Regression
- **Type**: Linear classifier
- **Method**: Maximum likelihood
- **Good for**: Binary/multiclass text
- **Speed**: Fast
- **Typical accuracy**: 75-88%

### Random Forest
- **Type**: Ensemble (multiple decision trees)
- **Method**: Voting from trees
- **Good for**: Complex patterns
- **Speed**: Slower
- **Typical accuracy**: 78-90%

## Example Output

```
======================================================================
✅ DATA LOADED SUCCESSFULLY
======================================================================
Dataset Shape: (400, 2)

Columns: ['text', 'stars']

======================================================================
📊 EXPLORATORY DATA ANALYSIS
======================================================================

1. RATING DISTRIBUTION:
5    80
4    80
3    80
2    80
1    80

2. TEXT STATISTICS:
Average review length: 67 characters
Average word count: 11 words

======================================================================
🤖 BUILDING MODELS
======================================================================

1. MULTINOMIAL NAIVE BAYES:
   ✅ Trained successfully

2. LOGISTIC REGRESSION:
   ✅ Trained successfully

3. RANDOM FOREST:
   ✅ Trained successfully

======================================================================
📊 MODEL EVALUATION
======================================================================

NAIVE BAYES
Accuracy: 0.8625
F1-Score: 0.8598

LOGISTIC REGRESSION
Accuracy: 0.9125
F1-Score: 0.9104

RANDOM FOREST
Accuracy: 0.8875
F1-Score: 0.8847

======================================================================
🏆 BEST MODEL SELECTION
======================================================================

📊 MODEL COMPARISON:
              Model  Accuracy  F1-Score
        Naive Bayes    0.8625    0.8598
Logistic Regression    0.9125    0.9104
      Random Forest    0.8875    0.8847

🏆 BEST MODEL: Logistic Regression
   Accuracy: 0.9125
```

## Output Files

1. **eda_analysis.png** - EDA visualizations
2. **model_comparison.png** - Model performance comparison

## Text Preprocessing Steps

```python
Original: "This place is AMAZING!!! Best food ever."
Cleaned:  "this place is amazing best food ever"
```

1. **Lowercase**: Consistency
2. **Remove punctuation**: Focus on words
3. **Remove whitespace**: Clean formatting

## Feature Engineering

### TF-IDF Parameters:
- **max_features**: 1000 (vocabulary size)
- **ngram_range**: (1, 2) (unigrams + bigrams)
- **Output**: Sparse matrix (efficient storage)

### Example Features:
```
['amazing', 'best', 'food', 'great', 'love', 
 'place', 'terrible', 'worst', 'amazing food', 'best place']
```

## Model Selection Criteria

Choose model based on:
1. **Accuracy**: Overall correctness
2. **F1-Score**: Balanced metric
3. **Speed**: Training/prediction time
4. **Interpretability**: Understanding predictions

## Making Predictions

```python
# Example usage
rating_model.predict_rating("Absolutely fantastic restaurant!")
# Output: Predicted Rating: 5 stars

rating_model.predict_rating("Disappointing and overpriced.")
# Output: Predicted Rating: 2 stars
```

## Class Architecture

```python
class RatingPrediction:
    def load_data()                  # Load CSV
    def create_sample_dataset()      # Generate samples
    def exploratory_data_analysis()  # EDA with plots
    def text_preprocessing()         # Clean text
    def prepare_data()               # Vectorization
    def build_models()               # Train 3 models
    def evaluate_models()            # Calculate metrics
    def visualize_results()          # Create plots
    def find_best_model()            # Select winner
    def predict_rating()             # Predict new reviews
    def run_complete_pipeline()      # Full workflow
```

## Performance Benchmarks

| Rating | Typical Accuracy |
|--------|------------------|
| 1 star | High (extreme) |
| 2 star | Moderate |
| 3 star | Low (neutral) |
| 4 star | Moderate |
| 5 star | High (extreme) |

**Note**: 3-star (neutral) reviews are hardest to classify.

## Improvements

### Advanced Preprocessing:
- Stemming/Lemmatization
- Stop word removal
- Spell correction
- Emoji handling

### Advanced Features:
- Word embeddings (Word2Vec, GloVe)
- Sentence embeddings
- Sentiment scores
- Review length features

### Advanced Models:
- Support Vector Machines (SVM)
- XGBoost
- LSTM (Deep Learning)
- BERT (Transformers)

## Common NLP Challenges

### Sarcasm
```
"Oh great, another terrible restaurant" → Actually 1 star, not 5
```

### Negation
```
"not good" ≠ "good"
```

### Neutral Reviews
```
"It's okay, nothing special" → Hard to classify (2, 3, or 4?)
```

## Real-World Applications

1. **Customer Feedback Analysis**
   - Automatic sentiment detection
   - Priority flagging

2. **Review Filtering**
   - Detect fake reviews
   - Quality assessment

3. **Business Intelligence**
   - Trend analysis
   - Competitor comparison

4. **Response Automation**
   - Auto-respond to reviews
   - Escalate negative feedback

## Best Practices

✅ **Balance dataset** across all ratings  
✅ **Use stratified split** to maintain distribution  
✅ **Experiment with n-grams** for context  
✅ **Try different vectorizers** (Count vs TF-IDF)  
✅ **Clean text consistently** in train/test  
✅ **Validate on unseen data** for generalization  

## Common Mistakes

❌ Not cleaning text properly  
❌ Using test data for vectorizer fitting  
❌ Ignoring class imbalance  
❌ Not removing stop words (sometimes)  
❌ Overfitting on training data  

## Download Dataset

Full Yelp dataset:
```
https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset
```

## Project Structure
```
Data Science/
└── Introduction_to_NLP/
    ├── rating_prediction.py         # Main script
    ├── yelp.csv                      # Dataset
    ├── eda_analysis.png             # EDA output
    ├── model_comparison.png         # Model comparison
    └── README.md                     # Documentation
```

## Next Steps

1. **Deep Learning**: LSTM/BERT for better accuracy
2. **Aspect-Based**: Identify specific aspects (food, service)
3. **Multi-lingual**: Support reviews in other languages
4. **Real-time**: Deploy as API for live predictions
5. **Explainability**: Show which words influenced prediction
