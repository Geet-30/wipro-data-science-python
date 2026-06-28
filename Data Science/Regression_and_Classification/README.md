# Sales Prediction using Multiple Linear Regression

Complete regression pipeline for predicting sales based on advertising campaign expenses.

## Overview
Build and evaluate a Multiple Linear Regression model to predict product sales based on TV, Radio, and Newspaper advertising budgets.

## Dataset
**Advertising.csv**
- **Features**: TV, Radio, Newspaper (advertising budgets in thousands)
- **Target**: Sales (in thousands of units)
- **Samples**: ~200 observations
- **Source**: Kaggle

## Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

## Usage
```bash
python project1_sales_prediction.py
```

## Pipeline Stages

### 1. Load Data
- Read CSV into pandas DataFrame
- Display shape, columns, statistics
- Create sample data if file not found

### 2. Data Preprocessing
- Check for missing values (impute with median)
- Remove duplicate rows
- Validate non-negative budgets
- Detect outliers using IQR method

### 3. Handle Categorical Data
- Identify numeric vs categorical columns
- Encode categorical variables if present
- Define features and target variable

### 4. Exploratory Data Analysis
- **Distribution plots**: Histograms of all variables
- **Correlation matrix**: Heatmap showing relationships
- **Scatter plots**: Features vs Sales with trend lines
- **Pair plot**: Complete variable relationships

### 5. Build Multiple Linear Regression
- Split data (80% train, 20% test)
- Train Linear Regression model
- Display model coefficients and intercept
- Show regression equation

### 6. Model Evaluation
- **R² Score**: Coefficient of determination
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **Cross-validation**: 5-fold CV
- **Overfitting check**: Train vs Test comparison

## Key Metrics Explained

### R² Score (Coefficient of Determination)
- **Range**: 0 to 1
- **Interpretation**: Proportion of variance explained
- **Good value**: > 0.7
- **Excellent value**: > 0.9

### RMSE (Root Mean Squared Error)
- **Unit**: Same as target variable
- **Interpretation**: Average prediction error
- **Lower is better**

### MAE (Mean Absolute Error)
- **Unit**: Same as target variable
- **Interpretation**: Average absolute prediction error
- **More robust to outliers than RMSE**

## Model Equation

The Multiple Linear Regression model:

```
Sales = β₀ + β₁(TV) + β₂(Radio) + β₃(Newspaper)
```

Example output:
```
Sales = 4.6305 + (0.0545 × TV) + (0.1070 × Radio) + (0.0013 × Newspaper)
```

## Output Files

### Visualizations:
1. **eda_distributions.png** - Feature and target distributions
2. **eda_correlation.png** - Correlation matrix heatmap
3. **eda_scatter_plots.png** - Features vs Sales scatter plots
4. **eda_pairplot.png** - Pair plot of all variables
5. **model_predictions.png** - Actual vs Predicted plots
6. **model_residuals.png** - Residual analysis plots

## Example Output

```
======================================================================
✅ DATA LOADED SUCCESSFULLY
======================================================================
Dataset Shape: (200, 4)
Rows: 200 | Columns: 4

======================================================================
🤖 BUILDING MULTIPLE LINEAR REGRESSION MODEL
======================================================================

📊 Training set: 160 samples
📊 Testing set: 40 samples

📈 MODEL PARAMETERS:
Intercept: 4.6305
Coefficients:
   TV: 0.0545
   Radio: 0.1070
   Newspaper: 0.0013

======================================================================
📊 MODEL EVALUATION
======================================================================

2. TESTING SET PERFORMANCE:
   R² Score: 0.8972
   Mean Squared Error (MSE): 3.2456
   Root Mean Squared Error (RMSE): 1.8016
   Mean Absolute Error (MAE): 1.4253

4. MODEL INTERPRETATION:
   ✅ Excellent model performance (R² > 0.9)

5. OVERFITTING CHECK:
   ✅ No overfitting detected (difference: 0.0234)
```

## Class Architecture

```python
class SalesPrediction:
    def load_data()                  # Load CSV
    def create_sample_dataset()      # Generate sample data
    def data_preprocessing()         # Clean data
    def handle_categorical_data()    # Encode categories
    def exploratory_data_analysis()  # EDA with plots
    def build_model()                # Train regression model
    def evaluate_model()             # Calculate metrics
    def visualize_predictions()      # Actual vs Predicted
    def visualize_residuals()        # Residual diagnostics
    def make_prediction()            # Predict for new data
    def run_complete_pipeline()      # Full workflow
```

## Key Insights

### Typical Findings:
- **TV**: Strong positive correlation with Sales (0.78)
- **Radio**: Moderate positive correlation (0.58)
- **Newspaper**: Weak correlation (0.23)

### Business Implications:
- TV advertising has highest ROI
- Radio advertising is moderately effective
- Newspaper has minimal impact on sales

## Making Predictions

```python
# Example: Predict sales for advertising budgets
sales_model.make_prediction(
    tv_budget=230,      # $230k on TV
    radio_budget=37,    # $37k on Radio
    newspaper_budget=69 # $69k on Newspaper
)

# Output: Predicted Sales: $20.52k
```

## Residual Analysis

### What to Look For:
1. **Random scatter**: Residuals should be randomly distributed
2. **Zero mean**: Residuals centered around 0
3. **Constant variance**: Homoscedasticity
4. **Normal distribution**: Bell-shaped residual histogram

### Red Flags:
- **Patterns in residuals**: Model missing relationships
- **Funnel shape**: Heteroscedasticity
- **Skewed distribution**: Non-normal errors

## Model Assumptions

Multiple Linear Regression assumes:
1. **Linearity**: Linear relationship between X and Y
2. **Independence**: Observations are independent
3. **Homoscedasticity**: Constant variance of residuals
4. **Normality**: Residuals are normally distributed
5. **No multicollinearity**: Features not highly correlated

## Validation Techniques

### Train-Test Split
- 80% training, 20% testing
- Evaluates generalization

### Cross-Validation
- 5-fold CV
- More robust performance estimate

### Residual Analysis
- Visual inspection of residuals
- Check model assumptions

## Improving the Model

### Feature Engineering:
```python
# Interaction terms
df['TV_Radio'] = df['TV'] * df['Radio']

# Polynomial features
df['TV_squared'] = df['TV'] ** 2

# Log transformation
df['log_Sales'] = np.log(df['Sales'])
```

### Alternative Models:
- Ridge Regression (L2 regularization)
- Lasso Regression (L1 regularization)
- Polynomial Regression
- Random Forest Regressor

## Real-World Applications

1. **Marketing Budget Allocation**
   - Optimize ad spend across channels
   - Maximize ROI

2. **Sales Forecasting**
   - Predict future sales
   - Inventory planning

3. **Campaign Effectiveness**
   - Measure impact of advertising
   - A/B testing

4. **Strategic Planning**
   - Budget recommendations
   - Resource allocation

## Best Practices

✅ **Always split data** before training  
✅ **Check assumptions** using residual plots  
✅ **Validate with cross-validation**  
✅ **Test for overfitting**  
✅ **Interpret coefficients** in business context  
✅ **Document model limitations**  

## Common Pitfalls

❌ Training on all data (no test set)  
❌ Ignoring outliers  
❌ Not checking multicollinearity  
❌ Extrapolating beyond data range  
❌ Confusing correlation with causation  

## Performance Benchmarks

| R² Score | Interpretation |
|----------|----------------|
| > 0.9    | Excellent      |
| 0.7-0.9  | Good           |
| 0.5-0.7  | Moderate       |
| < 0.5    | Poor           |

## Download Dataset

Full dataset available at:
```
https://www.kaggle.com/datasets/ashydv/advertising-dataset
```

## Project Structure
```
Data Science/
└── Regression_and_Classification/
    ├── project1_sales_prediction.py      # Main script
    ├── Advertising.csv                    # Dataset
    ├── eda_distributions.png             # EDA output
    ├── eda_correlation.png               # EDA output
    ├── eda_scatter_plots.png             # EDA output
    ├── eda_pairplot.png                  # EDA output
    ├── model_predictions.png             # Model output
    ├── model_residuals.png               # Model output
    └── README.md                          # Documentation
```

## Next Steps

After building baseline model:
1. **Feature selection** - Remove low-impact features
2. **Regularization** - Ridge/Lasso for overfitting
3. **Ensemble methods** - Random Forest, Gradient Boosting
4. **Hyperparameter tuning** - Grid/Random search
5. **Deployment** - API for real-time predictions
