# Wipro Data Science with Python

Complete collection of Data Science and Python programming projects covering fundamentals to advanced topics including Machine Learning, NLP, and Data Analysis.

## 📚 Repository Structure

```
├── Python/                              # Python Programming Fundamentals
│   ├── Data Structures/                 # Data structure implementations
│   ├── functions_modules_packages/      # Modular programming
│   ├── Command_Line_Arguments/          # CLI applications
│   ├── IO_Operations/                   # File I/O operations
│   └── Exception_Handling/              # Error handling practices
│
└── Data Science/                        # Data Science & Machine Learning
    ├── Data Preprocessing/              # Data cleaning & preparation
    ├── matplotlib/                      # Data visualization & EDA
    ├── Regression_and_Classification/   # ML models
    └── Introduction_to_NLP/             # Natural Language Processing
```

## 🐍 Python Projects

### Data Structures
- **Project 1**: Runner-up Score Finder
- **Project 2**: Runner-up Score (Alternative approach)
- **Project 3**: Student Records & Average Calculator
- **Project 4**: Name Occurrence Counter

### Functions, Modules & Packages
- **Project 1**: Color Sorter with hyphen-separated sequences
- **Project 2**: Name Analyzer Module (palindrome, vowel counter, letter frequency)

### Command Line Arguments
- **Project 1 (Happiness)**: Calculate happiness from liked/disliked numbers

### IO Operations
- **Project 1**: Secret Message Finder from files

### Exception Handling
- **Project 1 (Purchase)**: Purchase receipt analyzer with comprehensive error handling

## 📊 Data Science Projects

### Data Preprocessing
**Project: House Price Prediction**
- Melbourne housing dataset preprocessing
- Missing value handling
- Categorical encoding
- Feature engineering
- **Dataset**: melb_data.csv

### Matplotlib & EDA
**Project: Diabetes EDA**
- Comprehensive exploratory data analysis
- Univariate & bivariate analysis
- Statistical visualizations
- PIMA Indians Diabetes dataset
- **Dataset**: Diabetes.csv

### Regression & Classification

#### Project 1: Sales Prediction
- **Model**: Multiple Linear Regression
- **Features**: TV, Radio, Newspaper advertising budgets
- **Target**: Sales
- **Metrics**: R², RMSE, MAE
- **Dataset**: Advertising.csv

#### Project 2: Diabetes Prediction
- **Models**: Logistic Regression & K-Nearest Neighbors
- **Features**: 8 medical indicators
- **Target**: Binary diabetes outcome
- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Dataset**: PIMA Indians Diabetes

### Introduction to NLP
**Project: Rating Prediction**
- **Task**: Predict star ratings from customer reviews
- **Models**: Naive Bayes, Logistic Regression, Random Forest
- **Technique**: TF-IDF vectorization with n-grams
- **Dataset**: Yelp reviews (yelp.csv)

## 🚀 Getting Started

### Prerequisites
```bash
# Python 3.8+
python --version

# Install required packages
pip install -r requirements.txt
```

### Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/wipro-data-science-python.git

# Navigate to project directory
cd wipro-data-science-python

# Install dependencies
pip install -r requirements.txt
```

## 📦 Dependencies

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
scipy>=1.10.0
```

## 🎯 Key Features

### Python Programming
✅ Data structure manipulation  
✅ Modular code design with functions  
✅ Command-line argument handling  
✅ File I/O operations  
✅ Comprehensive exception handling  

### Data Science & ML
✅ Complete data preprocessing pipelines  
✅ Exploratory Data Analysis (EDA)  
✅ Multiple regression models  
✅ Classification algorithms  
✅ Natural Language Processing  
✅ Model comparison & evaluation  
✅ Professional visualizations  

## 📖 Project Highlights

### Advanced Implementations
- **Class-based architecture** for reusable code
- **Comprehensive error handling** in all projects
- **Professional documentation** with detailed READMEs
- **Multiple model comparisons** with winner selection
- **High-quality visualizations** (300 DPI)
- **Sample dataset generation** when files missing

### Best Practices
- Stratified train-test splits
- Cross-validation for robust estimates
- Feature scaling for distance-based models
- Hyperparameter tuning (GridSearchCV)
- Confusion matrices and classification reports
- ROC curves and AUC scores

## 🎓 Learning Outcomes

After completing these projects, you will understand:

1. **Python Fundamentals**
   - Data structures and algorithms
   - Object-oriented programming
   - File operations and error handling

2. **Data Science Workflow**
   - Data loading and exploration
   - Data cleaning and preprocessing
   - Feature engineering
   - Model building and evaluation

3. **Machine Learning**
   - Regression (Linear, Multiple)
   - Classification (Logistic, KNN, Naive Bayes, Random Forest)
   - Model evaluation metrics
   - Hyperparameter tuning

4. **Natural Language Processing**
   - Text preprocessing
   - TF-IDF vectorization
   - Text classification
   - Sentiment analysis

## 📊 Sample Results

### Sales Prediction (Linear Regression)
- R² Score: ~0.90
- RMSE: ~1.80
- Strong correlation between TV advertising and sales

### Diabetes Prediction (Classification)
- Logistic Regression Accuracy: ~77-78%
- KNN Accuracy: ~76-77%
- ROC-AUC: ~0.84

### Rating Prediction (NLP)
- Logistic Regression Accuracy: ~91%
- Successfully predicts 1-5 star ratings
- TF-IDF with bigrams captures context

## 🛠️ Usage Examples

### Python Projects
```bash
# Run data structures project
cd Python/Data\ Structures/MiniProject1
python data_structures_project3.py

# Run command line arguments project
cd Python/Command_Line_Arguments
python project1_happiness.py "3-1" "5-7" "1-5-3-8"
```

### Data Science Projects
```bash
# Run sales prediction
cd Data\ Science/Regression_and_Classification
python project1_sales_prediction.py

# Run diabetes prediction
python project2_diabetes_prediction.py

# Run NLP rating prediction
cd ../Introduction_to_NLP
python rating_prediction.py
```

## 📝 Documentation

Each project includes:
- **README.md**: Complete documentation
- **Code comments**: Inline explanations
- **Docstrings**: Function/class documentation
- **Usage examples**: How to run
- **Output samples**: Expected results

## 🤝 Contributing

This is an educational repository. Feel free to:
- Fork the repository
- Create feature branches
- Submit pull requests
- Report issues
- Suggest improvements

## 📄 License

This project is created for educational purposes as part of the Wipro Data Science with Python training program.

## 👤 Author

**Wipro Data Science Training Program**
- Repository: [GitHub Link]
- Created: 2026

## 🙏 Acknowledgments

- Wipro for the comprehensive curriculum
- Kaggle for datasets
- scikit-learn community
- Open-source Python ecosystem

## 📞 Contact

For questions or feedback, please open an issue in the repository.

---

**⭐ If you find this repository helpful, please consider giving it a star!**
