# Data Preprocessing: House Price Prediction

Complete data preprocessing pipeline for the Melbourne Housing Dataset.

## Overview
Comprehensive preprocessing system that handles all aspects of data cleaning and preparation for machine learning.

## Dataset
**melb_data.csv** - Melbourne Housing Market Dataset
- Download from: [Kaggle - Melbourne Housing Dataset](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot)
- Contains: Property prices, locations, features, and metadata

## Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage
```bash
python house_price_preprocessing.py
```

## Pipeline Stages

### 1. Load Data
- Read CSV file into pandas DataFrame
- Create backup of original data
- Display dataset shape and structure

### 2. Explore Data
- Show first few rows
- Display data types
- Calculate statistics
- Identify missing values
- Classify numeric vs categorical columns

### 3. Handle Inappropriate Data
- Remove duplicate rows
- Filter negative prices
- Remove unrealistic values (e.g., >10 bedrooms)
- Validate room counts (>0)
- Drop rows with missing target variable

### 4. Handle Missing Data
- **Strategy A**: Drop columns with >50% missing values
- **Strategy B**: Fill numeric columns with median
- **Strategy C**: Fill categorical columns with mode or 'Unknown'

### 5. Handle Categorical Data
- Identify all categorical columns
- Apply Label Encoding
- Store encoders for inverse transformation
- Handle high cardinality columns

### 6. Visualize Impact
- Dataset shape comparison
- Missing values reduction
- Price distribution
- Data types distribution

### 7. Generate Report
- Transformation summary
- Data quality metrics
- Preprocessing statistics

## Features

✅ **Comprehensive Pipeline**
- End-to-end preprocessing automation
- Modular, reusable class design
- Each step clearly documented

✅ **Robust Error Handling**
- File not found handling
- Missing data strategies
- Invalid value detection

✅ **Professional Reporting**
- Detailed console output
- Visual impact analysis
- Preprocessing summary

✅ **Production Ready**
- Clean, maintainable code
- Proper documentation
- Save/load functionality

## Class Architecture

```python
class HousePricePreprocessor:
    def load_data()                    # Load CSV
    def explore_data()                 # EDA
    def handle_inappropriate_data()    # Clean invalid data
    def handle_missing_data()          # Impute missing values
    def handle_categorical_data()      # Encode categories
    def visualize_preprocessing_impact() # Create plots
    def save_preprocessed_data()       # Export cleaned data
    def generate_preprocessing_report() # Summary report
    def run_full_preprocessing()       # Execute pipeline
```

## Output Files

1. **melb_data_preprocessed.csv** - Cleaned dataset ready for ML
2. **preprocessing_impact.png** - Visualization of preprocessing effects

## Example Output

```
======================================================================
✅ DATA LOADED SUCCESSFULLY
======================================================================
Dataset Shape: (13580, 21)
Rows: 13580 | Columns: 21

======================================================================
🔧 HANDLING INAPPROPRIATE DATA
======================================================================
✅ Removed 0 duplicate rows
✅ No negative prices found
✅ Removed 3 rows with unrealistic bedroom count (>10)

📊 Total rows removed: 3
📊 Remaining rows: 13577

======================================================================
🔧 HANDLING MISSING DATA
======================================================================
✅ Dropped columns with >50% missing values: ['BuildingArea', 'YearBuilt']

📊 Imputing numeric columns with median:
   - Price: 0 values filled with median (870000.00)
   - Car: 62 values filled with median (2.00)

📝 Imputing categorical columns:
   - CouncilArea: 1369 values filled with mode ('Moreland City Council')

✅ Missing values remaining: 0

======================================================================
🔧 HANDLING CATEGORICAL DATA
======================================================================
📝 Encoding 'Suburb' (314 unique values)
   ⚠️  Warning: High cardinality (314 values)
   💡 Consider dropping this column or using target encoding
   ✅ Label encoded: Suburb
```

## Key Preprocessing Decisions

### Missing Data
- **Drop**: Columns with >50% missing (BuildingArea, YearBuilt)
- **Median**: Numeric features (Car, Bathroom, Landsize)
- **Mode**: Categorical features (CouncilArea, Regionname)

### Inappropriate Data
- Remove duplicates
- Filter negative/zero prices
- Remove extreme outliers (>10 bedrooms)
- Validate all room counts

### Categorical Encoding
- **Label Encoding**: For all categorical variables
- **Consideration**: High cardinality columns (Suburb, Address)
- **Alternative**: One-hot encoding for low cardinality

## Advanced Techniques

### Handle High Cardinality
```python
# Option 1: Drop column
if unique_values > 50:
    df = df.drop(columns=[col])

# Option 2: Target encoding (for regression)
# Option 3: Frequency encoding
# Option 4: Group rare categories
```

### Feature Scaling (Optional)
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
```

### Date Feature Engineering
```python
df['Date'] = pd.to_datetime(df['Date'])
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['DayOfWeek'] = df['Date'].dt.dayofweek
```

## Best Practices

1. **Always backup original data** before preprocessing
2. **Understand your data** before applying transformations
3. **Document decisions** about handling missing values
4. **Validate results** after each preprocessing step
5. **Save preprocessing parameters** (encoders, scalers) for production

## Next Steps

After preprocessing, you can:
1. **Feature Engineering** - Create new features
2. **Feature Selection** - Select most important features
3. **Model Training** - Train ML models
4. **Model Evaluation** - Test model performance

## Common Issues

**High Memory Usage:**
- Process in chunks for large datasets
- Use categorical dtypes for memory efficiency

**Encoding Issues:**
- Save LabelEncoder objects for inverse transformation
- Use same encoders for training and test sets

**Missing Target Variable:**
- Always remove rows where target is missing
- Never impute target variable values

## Project Structure
```
Data Science/
└── Data Preprocessing/
    ├── house_price_preprocessing.py  # Main script
    ├── melb_data.csv                 # Original dataset
    ├── melb_data_preprocessed.csv    # Cleaned dataset
    ├── preprocessing_impact.png       # Visualizations
    └── README.md                      # Documentation
```
