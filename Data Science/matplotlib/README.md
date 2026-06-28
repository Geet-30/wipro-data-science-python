# Exploratory Data Analysis: Diabetes Prediction

Comprehensive EDA for the Pima Indians Diabetes Dataset using matplotlib and seaborn.

## Overview
Complete exploratory data analysis pipeline covering data loading, preprocessing, univariate analysis, and bivariate analysis.

## Dataset
**Diabetes.csv** - Pima Indians Diabetes Dataset
- **Source**: Kaggle
- **Instances**: 768 samples
- **Features**: 8 numeric predictive attributes
- **Target**: Binary classification (0=No Diabetes, 1=Diabetes)

### Features Description
1. **Pregnancies**: Number of times pregnant
2. **Glucose**: Plasma glucose concentration (2 hours in oral glucose tolerance test)
3. **BloodPressure**: Diastolic blood pressure (mm Hg)
4. **SkinThickness**: Triceps skin fold thickness (mm)
5. **Insulin**: 2-Hour serum insulin (mu U/ml)
6. **BMI**: Body mass index (weight in kg/(height in m)^2)
7. **DiabetesPedigreeFunction**: Diabetes pedigree function (genetic influence)
8. **Age**: Age in years
9. **Outcome**: Target variable (0 or 1)

## Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

## Usage
```bash
python diabetes_eda.py
```

## EDA Pipeline Stages

### 1. Load Data
- Read CSV into pandas DataFrame
- Display shape, columns, and data types
- Show first few rows and basic info

### 2. Data Preprocessing
- **Missing Values**: Check and handle
- **Duplicates**: Identify and remove
- **Zero Values**: Replace biological impossibilities (e.g., 0 glucose, 0 BMI)
- **Outliers**: Detect using IQR method
- **Statistical Summary**: Calculate descriptive statistics

### 3. Handle Categorical Data
- Identify numeric vs categorical columns
- Encode categorical variables (if any)
- Analyze target variable distribution
- Check class imbalance

### 4. Univariate Analysis
Analyze each variable independently:

**Histograms**
- Distribution of each feature
- Mean and median lines
- Identify skewness

**Box Plots**
- Outlier detection
- Quartile visualization
- Range identification

**Density Plots (KDE)**
- Smooth distribution curves
- Probability density estimation

**Summary Statistics**
- Mean, median, std dev
- Min, max values
- Skewness and kurtosis

### 5. Bivariate Analysis
Explore relationships between variables:

**Correlation Matrix**
- Heatmap showing all correlations
- Identify multicollinearity
- Feature relationships

**Feature vs Target**
- Overlapping histograms by outcome
- Distribution comparison
- Class separation analysis

**Pair Plots**
- Scatter plot matrix
- Colored by target variable
- Identify patterns and clusters

**Box Plots by Target**
- Feature distributions per class
- Median comparison
- Spread analysis

**Scatter Plots**
- Top correlated features vs target
- Relationship visualization
- Trend identification

## Output Files

### Visualizations Created:
1. **univariate_histograms.png** - Feature distributions
2. **univariate_boxplots.png** - Outlier detection
3. **univariate_density.png** - Density curves
4. **bivariate_correlation.png** - Correlation heatmap
5. **bivariate_target_distributions.png** - Features by outcome
6. **bivariate_pairplot.png** - Pair plot matrix
7. **bivariate_boxplots_by_target.png** - Box plots by class
8. **bivariate_scatter.png** - Key scatter plots

## Key Insights

### Data Quality Issues
- **Zero Values**: Glucose, BloodPressure, SkinThickness, Insulin, BMI
  - Biologically impossible → Replaced with median
- **Missing Data**: Represented as zeros in original dataset
- **Outliers**: Present in multiple features (handled via IQR)

### Target Distribution
- Class 0 (No Diabetes): ~65%
- Class 1 (Diabetes): ~35%
- Moderate class imbalance

### Feature Correlations
Typical findings (dataset-dependent):
- **High correlation**: Age & Pregnancies
- **Moderate correlation**: Glucose & Outcome
- **Low correlation**: BloodPressure & BMI

## Class Architecture

```python
class DiabetesEDA:
    def load_data()              # Load CSV
    def data_preprocessing()     # Clean and prepare
    def handle_categorical_data() # Encode categories
    def univariate_analysis()    # Single variable analysis
    def bivariate_analysis()     # Relationship analysis
    def generate_eda_report()    # Summary report
    def run_complete_eda()       # Full pipeline
```

## Example Output

```
======================================================================
✅ DATA LOADED SUCCESSFULLY
======================================================================
Dataset Shape: (768, 9)
Rows: 768 | Columns: 9

======================================================================
🔧 DATA PREPROCESSING
======================================================================

1. MISSING VALUES ANALYSIS:
✅ No missing values found!

2. DUPLICATE ROWS:
✅ No duplicate rows found

3. ZERO VALUES ANALYSIS:
   Glucose: 5 zero values (0.65%)
   ✅ Replaced with median: 117.00
   BloodPressure: 35 zero values (4.56%)
   ✅ Replaced with median: 72.00

======================================================================
📊 UNIVARIATE ANALYSIS
======================================================================
✅ Histograms saved as 'univariate_histograms.png'
✅ Box plots saved as 'univariate_boxplots.png'
✅ Density plots saved as 'univariate_density.png'

======================================================================
📊 BIVARIATE ANALYSIS
======================================================================
✅ Correlation matrix saved as 'bivariate_correlation.png'

📊 Highly Correlated Feature Pairs (|correlation| > 0.5):
   Age <-> Pregnancies: 0.544

✅ All visualizations created successfully!
```

## Statistical Techniques Used

### Univariate Analysis
- **Histogram**: Frequency distribution
- **Box Plot**: Five-number summary (min, Q1, median, Q3, max)
- **KDE**: Kernel Density Estimation for smooth curves
- **Skewness**: Measure of asymmetry
- **Kurtosis**: Measure of tail heaviness

### Bivariate Analysis
- **Pearson Correlation**: Linear relationship strength
- **Scatter Plot**: Visual relationship inspection
- **Group Comparison**: Distribution by target class
- **Pair Plot**: Multiple scatter plots matrix

## Best Practices Demonstrated

1. **Data Backup**: Keep original data unchanged
2. **Comprehensive Checks**: Missing, duplicates, outliers, zeros
3. **Domain Knowledge**: Handle biological impossibilities
4. **Multiple Visualizations**: Different perspectives on data
5. **Clear Documentation**: Annotated plots and reports
6. **High Quality Output**: 300 DPI images for presentations

## Common Findings

### Typical Patterns:
- **Glucose**: Strong predictor (higher in diabetic patients)
- **BMI**: Moderate predictor (obesity link)
- **Age**: Older patients higher risk
- **Pregnancies**: Correlation with age
- **Insulin**: High zero values (measurement issues)

## Next Steps After EDA

1. **Feature Engineering**
   - Create interaction terms
   - Polynomial features
   - Binning continuous variables

2. **Feature Selection**
   - Remove low-correlation features
   - Handle multicollinearity
   - Use domain expertise

3. **Model Training**
   - Logistic Regression (baseline)
   - Random Forest
   - XGBoost
   - Neural Networks

4. **Model Evaluation**
   - Accuracy, Precision, Recall
   - ROC-AUC score
   - Confusion matrix
   - Cross-validation

## Download Full Dataset

For complete dataset (768 samples):
```
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
```

## Customization

### Modify visualizations:
```python
# Change color schemes
sns.set_palette("Set2")

# Adjust figure sizes
plt.rcParams['figure.figsize'] = (15, 8)

# Change histogram bins
df[col].hist(bins=50)
```

### Add custom analysis:
```python
# Chi-square test
from scipy.stats import chi2_contingency

# T-test between groups
from scipy.stats import ttest_ind
```

## Tips for Interpretation

- **Skewness > 0**: Right-skewed (tail on right)
- **Skewness < 0**: Left-skewed (tail on left)
- **|Correlation| > 0.7**: Strong linear relationship
- **p-value < 0.05**: Statistically significant

## Project Structure
```
Data Science/
└── matplotlib/
    ├── diabetes_eda.py                          # Main script
    ├── Diabetes.csv                             # Dataset
    ├── univariate_histograms.png               # Output
    ├── univariate_boxplots.png                 # Output
    ├── univariate_density.png                  # Output
    ├── bivariate_correlation.png               # Output
    ├── bivariate_target_distributions.png      # Output
    ├── bivariate_pairplot.png                  # Output
    ├── bivariate_boxplots_by_target.png       # Output
    ├── bivariate_scatter.png                   # Output
    └── README.md                                # Documentation
```
