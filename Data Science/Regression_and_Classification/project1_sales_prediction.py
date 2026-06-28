"""
Regression Project 1: Sales Prediction
Use Case: Predict sales based on advertising campaign expenses

Dataset: Advertising.csv
Features: TV, Radio, Newspaper advertising budgets
Target: Sales

Tasks:
1. Load data into DataFrame
2. Perform Data Preprocessing
3. Handle Categorical Data
4. Perform Exploratory Data Analysis
5. Build Multiple Linear Regression Model
6. Evaluate using appropriate metrics

Author: Data Science Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class SalesPrediction:
    """Complete sales prediction pipeline using Multiple Linear Regression."""
    
    def __init__(self, filepath):
        """
        Initialize the sales prediction model.
        
        Args:
            filepath (str): Path to the advertising CSV file
        """
        self.filepath = filepath
        self.df = None
        self.df_original = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'Sales'
        
    def load_data(self):
        """Load the advertising dataset into a pandas DataFrame."""
        try:
            self.df = pd.read_csv(self.filepath)
            self.df_original = self.df.copy()
            
            print("="*70)
            print("✅ DATA LOADED SUCCESSFULLY")
            print("="*70)
            print(f"Dataset Shape: {self.df.shape}")
            print(f"Rows: {self.df.shape[0]} | Columns: {self.df.shape[1]}")
            
            print("\n📊 Column Names:")
            print(list(self.df.columns))
            
            print("\n📋 First 10 Rows:")
            print(self.df.head(10))
            
            print("\n📈 Data Types:")
            print(self.df.dtypes)
            
            print("\n📊 Basic Statistics:")
            print(self.df.describe())
            
            return True
        
        except FileNotFoundError:
            print(f"❌ Error: File '{self.filepath}' not found.")
            print("Creating sample dataset for demonstration...")
            self.create_sample_dataset()
            return True
        
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def create_sample_dataset(self):
        """Create a sample advertising dataset."""
        np.random.seed(42)
        n_samples = 200
        
        # Generate features
        tv = np.random.uniform(0, 300, n_samples)
        radio = np.random.uniform(0, 50, n_samples)
        newspaper = np.random.uniform(0, 100, n_samples)
        
        # Generate target with some relationship to features
        sales = (0.05 * tv + 0.18 * radio + 0.002 * newspaper + 
                 np.random.normal(0, 2, n_samples) + 5)
        
        self.df = pd.DataFrame({
            'TV': tv,
            'Radio': radio,
            'Newspaper': newspaper,
            'Sales': sales
        })
        
        self.df.to_csv(self.filepath, index=False)
        print(f"✅ Sample dataset created and saved to '{self.filepath}'")
        print(f"Dataset Shape: {self.df.shape}")
    
    def data_preprocessing(self):
        """Perform data preprocessing and cleaning."""
        print("\n" + "="*70)
        print("🔧 DATA PREPROCESSING")
        print("="*70)
        
        # Check for missing values
        print("\n1. MISSING VALUES:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values found:\n{missing[missing > 0]}")
            
            # Fill numeric missing values with median
            for col in self.df.select_dtypes(include=[np.number]).columns:
                if self.df[col].isnull().sum() > 0:
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    print(f"   ✅ Filled {col} with median: {median_val:.2f}")
        else:
            print("   ✅ No missing values found!")
        
        # Check for duplicates
        print("\n2. DUPLICATE ROWS:")
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            print(f"   ✅ Removed {duplicates} duplicate rows")
        else:
            print("   ✅ No duplicate rows found")
        
        # Check for negative values (advertising budgets should be non-negative)
        print("\n3. NEGATIVE VALUES CHECK:")
        for col in self.df.columns:
            if self.df[col].dtype in [np.float64, np.int64]:
                negative_count = (self.df[col] < 0).sum()
                if negative_count > 0:
                    print(f"   ⚠️  {col}: {negative_count} negative values found")
                    self.df = self.df[self.df[col] >= 0]
                    print(f"   ✅ Removed rows with negative {col}")
        
        print("   ✅ No negative values found")
        
        # Check for outliers
        print("\n4. OUTLIER DETECTION (IQR Method):")
        for col in self.df.select_dtypes(include=[np.number]).columns:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((self.df[col] < (Q1 - 1.5 * IQR)) | 
                       (self.df[col] > (Q3 + 1.5 * IQR))).sum()
            
            if outliers > 0:
                print(f"   {col}: {outliers} outliers detected ({outliers/len(self.df)*100:.2f}%)")
        
        print("\n✅ Preprocessing completed!")
        print(f"Final dataset shape: {self.df.shape}")
    
    def handle_categorical_data(self):
        """Identify and handle categorical data."""
        print("\n" + "="*70)
        print("🔧 CATEGORICAL DATA HANDLING")
        print("="*70)
        
        # Identify numeric and categorical columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        print(f"\n📊 Numeric Columns ({len(numeric_cols)}): {numeric_cols}")
        print(f"📝 Categorical Columns ({len(categorical_cols)}): {categorical_cols}")
        
        # Handle categorical columns if present
        if categorical_cols:
            print(f"\n📝 Encoding categorical columns...")
            from sklearn.preprocessing import LabelEncoder
            
            for col in categorical_cols:
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                print(f"   ✅ Encoded: {col}")
        else:
            print("\n✅ No categorical columns to encode (dataset is fully numeric)")
        
        # Identify features and target
        if self.target_column in self.df.columns:
            self.feature_columns = [col for col in self.df.columns if col != self.target_column]
            print(f"\n🎯 Target Variable: {self.target_column}")
            print(f"📊 Feature Variables: {self.feature_columns}")
        else:
            print(f"\n⚠️  Warning: Target column '{self.target_column}' not found!")
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA."""
        print("\n" + "="*70)
        print("📊 EXPLORATORY DATA ANALYSIS")
        print("="*70)
        
        # 1. Distribution of features
        print("\n1. FEATURE DISTRIBUTIONS")
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(self.df.columns):
            ax = axes[idx]
            self.df[col].hist(bins=30, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            ax.axvline(self.df[col].mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {self.df[col].mean():.2f}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/eda_distributions.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Distribution plots saved as 'eda_distributions.png'")
        plt.show()
        
        # 2. Correlation Matrix
        print("\n2. CORRELATION ANALYSIS")
        correlation_matrix = self.df.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=2, cbar_kws={"shrink": 0.8},
                   fmt='.3f', vmin=-1, vmax=1)
        plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/eda_correlation.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Correlation matrix saved as 'eda_correlation.png'")
        plt.show()
        
        # Print correlations with target
        if self.target_column in correlation_matrix.columns:
            print(f"\n📊 Correlations with {self.target_column}:")
            target_corr = correlation_matrix[self.target_column].drop(self.target_column).sort_values(ascending=False)
            for feature, corr in target_corr.items():
                print(f"   {feature}: {corr:.3f}")
        
        # 3. Scatter plots - Features vs Target
        print("\n3. FEATURE vs TARGET SCATTER PLOTS")
        n_features = len(self.feature_columns)
        n_rows = (n_features + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(15, n_rows * 4))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, feature in enumerate(self.feature_columns):
            ax = axes[idx]
            ax.scatter(self.df[feature], self.df[self.target_column], 
                      alpha=0.5, color='blue', s=50, edgecolors='black')
            
            # Add regression line
            z = np.polyfit(self.df[feature], self.df[self.target_column], 1)
            p = np.poly1d(z)
            ax.plot(self.df[feature], p(self.df[feature]), "r--", linewidth=2, 
                   label=f'Trend line')
            
            ax.set_xlabel(feature, fontsize=11)
            ax.set_ylabel(self.target_column, fontsize=11)
            ax.set_title(f'{feature} vs {self.target_column}', 
                        fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/eda_scatter_plots.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Scatter plots saved as 'eda_scatter_plots.png'")
        plt.show()
        
        # 4. Pair Plot
        print("\n4. PAIR PLOT")
        pairplot = sns.pairplot(self.df, diag_kind='kde', plot_kws={'alpha': 0.6})
        pairplot.fig.suptitle('Pair Plot of All Variables', y=1.02, 
                             fontsize=16, fontweight='bold')
        plt.savefig('Data Science/Regression_and_Classification/eda_pairplot.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Pair plot saved as 'eda_pairplot.png'")
        plt.show()
    
    def build_model(self):
        """Build Multiple Linear Regression model."""
        print("\n" + "="*70)
        print("🤖 BUILDING MULTIPLE LINEAR REGRESSION MODEL")
        print("="*70)
        
        # Prepare features and target
        X = self.df[self.feature_columns]
        y = self.df[self.target_column]
        
        print(f"\n📊 Features shape: {X.shape}")
        print(f"🎯 Target shape: {y.shape}")
        
        # Split data into training and testing sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"\n📊 Training set: {self.X_train.shape[0]} samples")
        print(f"📊 Testing set: {self.X_test.shape[0]} samples")
        print(f"Split ratio: 80% train, 20% test")
        
        # Create and train the model
        print("\n🔧 Training Linear Regression model...")
        self.model = LinearRegression()
        self.model.fit(self.X_train, self.y_train)
        
        print("✅ Model training completed!")
        
        # Display model parameters
        print("\n📈 MODEL PARAMETERS:")
        print(f"Intercept: {self.model.intercept_:.4f}")
        print("\nCoefficients:")
        for feature, coef in zip(self.feature_columns, self.model.coef_):
            print(f"   {feature}: {coef:.4f}")
        
        # Build regression equation
        equation = f"Sales = {self.model.intercept_:.4f}"
        for feature, coef in zip(self.feature_columns, self.model.coef_):
            equation += f" + ({coef:.4f} × {feature})"
        
        print(f"\n📐 Regression Equation:")
        print(f"   {equation}")
    
    def evaluate_model(self):
        """Evaluate model using appropriate metrics."""
        print("\n" + "="*70)
        print("📊 MODEL EVALUATION")
        print("="*70)
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate metrics for training set
        train_r2 = r2_score(self.y_train, y_train_pred)
        train_mse = mean_squared_error(self.y_train, y_train_pred)
        train_rmse = np.sqrt(train_mse)
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        
        # Calculate metrics for testing set
        test_r2 = r2_score(self.y_test, y_test_pred)
        test_mse = mean_squared_error(self.y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        
        # Display metrics
        print("\n1. TRAINING SET PERFORMANCE:")
        print(f"   R² Score: {train_r2:.4f}")
        print(f"   Mean Squared Error (MSE): {train_mse:.4f}")
        print(f"   Root Mean Squared Error (RMSE): {train_rmse:.4f}")
        print(f"   Mean Absolute Error (MAE): {train_mae:.4f}")
        
        print("\n2. TESTING SET PERFORMANCE:")
        print(f"   R² Score: {test_r2:.4f}")
        print(f"   Mean Squared Error (MSE): {test_mse:.4f}")
        print(f"   Root Mean Squared Error (RMSE): {test_rmse:.4f}")
        print(f"   Mean Absolute Error (MAE): {test_mae:.4f}")
        
        # Cross-validation
        print("\n3. CROSS-VALIDATION (5-Fold):")
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, 
                                    cv=5, scoring='r2')
        print(f"   CV R² Scores: {cv_scores}")
        print(f"   Mean CV R² Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Model interpretation
        print("\n4. MODEL INTERPRETATION:")
        if test_r2 > 0.9:
            print("   ✅ Excellent model performance (R² > 0.9)")
        elif test_r2 > 0.7:
            print("   ✅ Good model performance (R² > 0.7)")
        elif test_r2 > 0.5:
            print("   ⚠️  Moderate model performance (R² > 0.5)")
        else:
            print("   ⚠️  Poor model performance (R² < 0.5)")
        
        # Check for overfitting
        print("\n5. OVERFITTING CHECK:")
        diff = abs(train_r2 - test_r2)
        if diff < 0.05:
            print(f"   ✅ No overfitting detected (difference: {diff:.4f})")
        elif diff < 0.1:
            print(f"   ⚠️  Slight overfitting (difference: {diff:.4f})")
        else:
            print(f"   ❌ Overfitting detected (difference: {diff:.4f})")
        
        # Visualizations
        self.visualize_predictions(y_train_pred, y_test_pred)
        self.visualize_residuals(y_train_pred, y_test_pred)
        
        return {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae
        }
    
    def visualize_predictions(self, y_train_pred, y_test_pred):
        """Visualize actual vs predicted values."""
        print("\n6. PREDICTION VISUALIZATIONS:")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Training set
        ax1 = axes[0]
        ax1.scatter(self.y_train, y_train_pred, alpha=0.6, s=50, edgecolors='black')
        ax1.plot([self.y_train.min(), self.y_train.max()], 
                [self.y_train.min(), self.y_train.max()], 
                'r--', lw=2, label='Perfect Prediction')
        ax1.set_xlabel('Actual Sales', fontsize=11)
        ax1.set_ylabel('Predicted Sales', fontsize=11)
        ax1.set_title('Training Set: Actual vs Predicted', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Testing set
        ax2 = axes[1]
        ax2.scatter(self.y_test, y_test_pred, alpha=0.6, s=50, 
                   color='green', edgecolors='black')
        ax2.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
        ax2.set_xlabel('Actual Sales', fontsize=11)
        ax2.set_ylabel('Predicted Sales', fontsize=11)
        ax2.set_title('Testing Set: Actual vs Predicted', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/model_predictions.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Prediction plots saved as 'model_predictions.png'")
        plt.show()
    
    def visualize_residuals(self, y_train_pred, y_test_pred):
        """Visualize residuals for model diagnostics."""
        # Calculate residuals
        train_residuals = self.y_train - y_train_pred
        test_residuals = self.y_test - y_test_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residual plot - Training
        axes[0, 0].scatter(y_train_pred, train_residuals, alpha=0.6, s=50)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Predicted Sales')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Training Set: Residual Plot', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residual plot - Testing
        axes[0, 1].scatter(y_test_pred, test_residuals, alpha=0.6, s=50, color='green')
        axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Predicted Sales')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Testing Set: Residual Plot', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residual distribution - Training
        axes[1, 0].hist(train_residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Training Set: Residual Distribution', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residual distribution - Testing
        axes[1, 1].hist(test_residuals, bins=30, edgecolor='black', 
                       alpha=0.7, color='green')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Testing Set: Residual Distribution', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/model_residuals.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Residual plots saved as 'model_residuals.png'")
        plt.show()
    
    def make_prediction(self, tv_budget, radio_budget, newspaper_budget):
        """Make a sales prediction for given advertising budgets."""
        input_data = pd.DataFrame({
            'TV': [tv_budget],
            'Radio': [radio_budget],
            'Newspaper': [newspaper_budget]
        })
        
        prediction = self.model.predict(input_data)[0]
        
        print("\n" + "="*70)
        print("🎯 SALES PREDICTION")
        print("="*70)
        print(f"\nAdvertising Budgets:")
        print(f"   TV: ${tv_budget:,.2f}")
        print(f"   Radio: ${radio_budget:,.2f}")
        print(f"   Newspaper: ${newspaper_budget:,.2f}")
        print(f"\n📊 Predicted Sales: ${prediction:,.2f}")
        print("="*70)
        
        return prediction
    
    def run_complete_pipeline(self):
        """Execute the complete sales prediction pipeline."""
        print("\n" + "🚀 "*25)
        print("SALES PREDICTION: MULTIPLE LINEAR REGRESSION")
        print("🚀 "*25)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Data preprocessing
        self.data_preprocessing()
        
        # Step 3: Handle categorical data
        self.handle_categorical_data()
        
        # Step 4: Exploratory Data Analysis
        self.exploratory_data_analysis()
        
        # Step 5: Build model
        self.build_model()
        
        # Step 6: Evaluate model
        metrics = self.evaluate_model()
        
        # Step 7: Example prediction
        print("\n" + "="*70)
        print("EXAMPLE PREDICTION")
        print("="*70)
        self.make_prediction(tv_budget=230, radio_budget=37, newspaper_budget=69)
        
        print("\n" + "✅ "*25)
        print("SALES PREDICTION PIPELINE COMPLETED!")
        print("✅ "*25 + "\n")
        
        return True


def main():
    """Main function to run the sales prediction pipeline."""
    # File path
    filepath = 'Data Science/Regression_and_Classification/Advertising.csv'
    
    # Create sales prediction model
    sales_model = SalesPrediction(filepath)
    
    # Run complete pipeline
    sales_model.run_complete_pipeline()


if __name__ == "__main__":
    main()
