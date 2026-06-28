# Diabetes Prediction using Classification Models

Binary classification project using Logistic Regression and K-Nearest Neighbors.

## Overview
Predict diabetes in patients using the PIMA Indians Diabetes Dataset with two different classification algorithms.

## Dataset
**PIMA Indians Diabetes Dataset**
- **Features**: 8 medical predictor variables
- **Target**: Binary (0=No Diabetes, 1=Diabetes)
- **Samples**: ~768 patients
- **Source**: Kaggle

### Features:
1. **Pregnancies**: Number of times pregnant
2. **Glucose**: Plasma glucose concentration
3. **BloodPressure**: Diastolic blood pressure (mm Hg)
4. **SkinThickness**: Triceps skin fold thickness (mm)
5. **Insulin**: 2-Hour serum insulin (mu U/ml)
6. **BMI**: Body mass index
7. **DiabetesPedigreeFunction**: Genetic influence
8. **Age**: Age in years

## Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage
```bash
python project2_diabetes_prediction.py
```

## Pipeline Stages

### 1. Load Data
- Read CSV into DataFrame
- Display structure and basic info

### 2. Data Preprocessing
- Handle missing values
- Replace biological impossibilities (zeros)
- Remove duplicates
- Statistical summary

### 3. Exploratory Data Analysis
- Target distribution analysis
- Correlation matrix heatmap
- Feature distributions by outcome
- Visual pattern identification

### 4. Data Preparation
- Feature-target separation
- Train-test split (80/20 stratified)
- Feature scaling (StandardScaler)

### 5. Logistic Regression
- Train model
- Display coefficients
- Make predictions

### 6. K-Nearest Neighbors
- Hyperparameter tuning (k=1-30)
- Find optimal k using GridSearchCV
- Train final model

### 7. Model Evaluation
Both models evaluated using:
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall**: Sensitivity/True positive rate
- **F1-Score**: Harmonic mean of precision/recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: TP, TN, FP, FN

### 8. Model Comparison
- Side-by-side metric comparison
- Visual comparison charts
- Winner determination
- Recommendation

## Classification Metrics Explained

### Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
Overall correctness of predictions

### Precision
```
Precision = TP / (TP + FP)
```
Of predicted positives, how many are actually positive?

### Recall (Sensitivity)
```
Recall = TP / (TP + FN)
```
Of actual positives, how many did we catch?

### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
Balanced measure combining precision and recall

### ROC-AUC
- **Range**: 0 to 1
- **0.5**: Random classifier
- **>0.8**: Good model
- **>0.9**: Excellent model

## Confusion Matrix

```
                Predicted
              0       1
Actual  0    TN      FP
        1    FN      TP
```

- **TN (True Negative)**: Correctly predicted no diabetes
- **FP (False Positive)**: Incorrectly predicted diabetes
- **FN (False Negative)**: Missed diabetes cases
- **TP (True Positive)**: Correctly predicted diabetes

## Example Output

```
======================================================================
🤖 LOGISTIC REGRESSION MODEL
======================================================================
✅ Model trained successfully!

📊 Model Coefficients:
   Pregnancies: 0.1234
   Glucose: 1.2345
   BloodPressure: -0.0234
   ...

======================================================================
📊 LOGISTIC REGRESSION - EVALUATION METRICS
======================================================================

1. CLASSIFICATION METRICS:
   Accuracy:  0.7792
   Precision: 0.7143
   Recall:    0.6250
   F1-Score:  0.6667
   ROC-AUC:   0.8421

2. CONFUSION MATRIX:
[[85 15]
 [18 36]]

======================================================================
🤖 K-NEAREST NEIGHBORS MODEL
======================================================================
🔍 Finding optimal k value...
✅ Optimal k: 11
   Best CV Score: 0.7656

======================================================================
🏆 MODEL COMPARISON & RECOMMENDATION
======================================================================

📊 DETAILED COMPARISON:
     Metric  Logistic Regression   KNN Winner
   Accuracy               0.7792  0.7662    LR
  Precision               0.7143  0.6923    LR
     Recall               0.6250  0.6429   KNN
   F1-Score               0.6667  0.6667   Tie
    ROC-AUC               0.8421  0.8235    LR

🏆 RECOMMENDATION:
   ✅ Logistic Regression is the BETTER model
   Wins: 3/5 metrics
```

## Output Files

1. **diabetes_correlation.png** - Correlation matrix heatmap
2. **diabetes_distributions.png** - Feature distributions by outcome
3. **diabetes_model_comparison.png** - Comprehensive model comparison

## Model Comparison Visualizations

### Included Charts:
1. Confusion matrices (both models)
2. ROC curves (both models)
3. Metrics bar chart comparison
4. Side-by-side performance

## Class Architecture

```python
class DiabetesPrediction:
    def load_data()                    # Load CSV
    def data_preprocessing()           # Clean data
    def exploratory_data_analysis()    # EDA with plots
    def prepare_data()                 # Split and scale
    def build_logistic_regression()    # Train LR
    def build_knn()                    # Train KNN with tuning
    def evaluate_model()               # Calculate metrics
    def visualize_results()            # Create plots
    def compare_models()               # Side-by-side comparison
    def run_complete_pipeline()        # Full workflow
```

## Key Insights

### Typical Results:
- **Logistic Regression**: 
  - Faster training
  - Interpretable coefficients
  - Good for linear relationships
  - Typical accuracy: 75-80%

- **K-Nearest Neighbors**:
  - Non-parametric
  - Captures non-linear patterns
  - Requires feature scaling
  - Typical accuracy: 72-77%

### Feature Importance (LR):
- **Glucose**: Strongest positive predictor
- **BMI**: Moderate positive predictor
- **Age**: Moderate positive predictor
- **Pregnancies**: Weak positive predictor

## When to Use Each Model

### Logistic Regression
✅ Need interpretable results  
✅ Linear relationships exist  
✅ Fast predictions required  
✅ Probabilistic outputs needed  

### K-Nearest Neighbors
✅ Non-linear patterns  
✅ No assumptions about data  
✅ Simple implementation  
✅ Small to medium datasets  

## Hyperparameter Tuning

### Logistic Regression:
- **C**: Regularization strength
- **penalty**: L1 or L2
- **solver**: Optimization algorithm

### KNN:
- **n_neighbors**: Number of neighbors (tuned 1-30)
- **weights**: 'uniform' or 'distance'
- **metric**: Distance metric

## Model Improvement Strategies

1. **Feature Engineering**
   - Create interaction terms
   - Polynomial features
   - Domain-specific features

2. **Handle Class Imbalance**
   - SMOTE (oversampling)
   - Class weights
   - Ensemble methods

3. **Advanced Models**
   - Random Forest
   - XGBoost
   - Neural Networks

4. **Cross-Validation**
   - Stratified K-Fold
   - Ensure robust estimates

## Medical Context

### False Negatives (FN):
- **Risk**: Missing diabetes cases
- **Impact**: Delayed treatment
- **Strategy**: Optimize for high recall

### False Positives (FP):
- **Risk**: Unnecessary concern
- **Impact**: Additional testing
- **Strategy**: Balance with precision

## Best Practices

✅ **Always scale features** for KNN  
✅ **Use stratified split** for imbalanced data  
✅ **Cross-validate** for robust estimates  
✅ **Consider medical context** when choosing metrics  
✅ **Tune hyperparameters** systematically  
✅ **Check for overfitting** via train/test comparison  

## Common Issues

❌ **Not scaling features**: KNN will fail  
❌ **Ignoring class imbalance**: Biased predictions  
❌ **Using accuracy alone**: Misleading for imbalanced data  
❌ **Not tuning k**: Suboptimal KNN performance  

## Performance Benchmarks

| Metric | Good | Excellent |
|--------|------|-----------|
| Accuracy | >0.75 | >0.85 |
| Precision | >0.70 | >0.85 |
| Recall | >0.65 | >0.80 |
| F1-Score | >0.70 | >0.85 |
| ROC-AUC | >0.80 | >0.90 |

## Download Dataset

```
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
```

## Project Structure
```
Data Science/
└── Regression_and_Classification/
    ├── project2_diabetes_prediction.py      # Main script
    ├── diabetes.csv                         # Dataset
    ├── diabetes_correlation.png            # Output
    ├── diabetes_distributions.png          # Output
    ├── diabetes_model_comparison.png       # Output
    └── PROJECT2_README.md                   # Documentation
```

## Next Steps

1. **Ensemble Methods**: Combine multiple models
2. **Deep Learning**: Neural networks
3. **Feature Selection**: Remove irrelevant features
4. **Deployment**: Create REST API
5. **Monitoring**: Track model performance over time
