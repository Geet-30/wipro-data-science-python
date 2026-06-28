"""
Exploratory Data Analysis (EDA): Diabetes Prediction
Dataset: Diabetes.csv (Pima Indians Diabetes Dataset)

Tasks:
1. Load data into DataFrame
2. Data Preprocessing
3. Handle Categorical Data
4. Perform Uni-variate Analysis
5. Perform Bi-variate Analysis

Author: Data Science Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class DiabetesEDA:
    """Comprehensive Exploratory Data Analysis for Diabetes Dataset."""
    
    def __init__(self, filepath):
        """
        Initialize the EDA analyzer.
        
        Args:
            filepath (str): Path to the diabetes CSV file
        """
        self.filepath = filepath
        self.df = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.target_column = 'Outcome'
        
    def load_data(self):
        """Load the diabetes dataset into a pandas DataFrame."""
        try:
            self.df = pd.read_csv(self.filepath)
            
            print("="*70)
            print("✅ DATA LOADED SUCCESSFULLY")
            print("="*70)
            print(f"Dataset Shape: {self.df.shape}")
            print(f"Rows: {self.df.shape[0]} | Columns: {self.df.shape[1]}")
            print(f"\nColumn Names: {list(self.df.columns)}")
            
            # Display first few rows
            print("\n📊 First 5 Rows:")
            print(self.df.head())
            
            # Display data types
            print("\n📋 Data Types:")
            print(self.df.dtypes)
            
            # Display basic info
            print("\n📈 Dataset Info:")
            print(self.df.info())
            
            return True
        
        except FileNotFoundError:
            print(f"❌ Error: File '{self.filepath}' not found.")
            print("Please download Diabetes.csv from Kaggle.")
            return False
        
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def data_preprocessing(self):
        """Perform data preprocessing and cleaning."""
        print("\n" + "="*70)
        print("🔧 DATA PREPROCESSING")
        print("="*70)
        
        # Check for missing values
        print("\n1. MISSING VALUES ANALYSIS:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values found:\n{missing[missing > 0]}")
        else:
            print("✅ No missing values found!")
        
        # Check for duplicate rows
        print("\n2. DUPLICATE ROWS:")
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            print(f"✅ Removed {duplicates} duplicate rows")
        else:
            print("✅ No duplicate rows found")
        
        # Handle zero values (in diabetes dataset, zeros are often missing data)
        print("\n3. ZERO VALUES ANALYSIS:")
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        for col in zero_cols:
            if col in self.df.columns:
                zero_count = (self.df[col] == 0).sum()
                if zero_count > 0:
                    print(f"   {col}: {zero_count} zero values ({zero_count/len(self.df)*100:.2f}%)")
                    # Replace zeros with NaN, then fill with median
                    self.df[col] = self.df[col].replace(0, np.nan)
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    print(f"   ✅ Replaced with median: {median_val:.2f}")
        
        # Statistical summary
        print("\n4. STATISTICAL SUMMARY:")
        print(self.df.describe())
        
        # Check for outliers using IQR
        print("\n5. OUTLIER DETECTION (IQR Method):")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_column in numeric_cols:
            numeric_cols.remove(self.target_column)
        
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound)).sum()
            
            if outliers > 0:
                print(f"   {col}: {outliers} outliers detected ({outliers/len(self.df)*100:.2f}%)")
        
        print("\n✅ Preprocessing completed!")
    
    def handle_categorical_data(self):
        """Identify and handle categorical data."""
        print("\n" + "="*70)
        print("🔧 CATEGORICAL DATA HANDLING")
        print("="*70)
        
        # Identify column types
        self.numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        print(f"\n📊 Numeric Columns ({len(self.numeric_columns)}): {self.numeric_columns}")
        print(f"📝 Categorical Columns ({len(self.categorical_columns)}): {self.categorical_columns}")
        
        # Check if Outcome is binary (0/1)
        if self.target_column in self.df.columns:
            unique_values = self.df[self.target_column].unique()
            print(f"\n🎯 Target Variable '{self.target_column}':")
            print(f"   Unique values: {unique_values}")
            print(f"   Value counts:\n{self.df[self.target_column].value_counts()}")
            
            # Calculate class distribution
            value_counts = self.df[self.target_column].value_counts()
            print(f"\n   Class Distribution:")
            for val, count in value_counts.items():
                print(f"   - Class {val}: {count} ({count/len(self.df)*100:.2f}%)")
        
        # Handle any categorical columns if present
        if self.categorical_columns:
            print(f"\n📝 Encoding categorical columns...")
            from sklearn.preprocessing import LabelEncoder
            
            for col in self.categorical_columns:
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col])
                print(f"   ✅ Encoded: {col}")
        else:
            print("\n✅ No categorical columns to encode (dataset is already numeric)")
    
    def univariate_analysis(self):
        """Perform univariate analysis on individual variables."""
        print("\n" + "="*70)
        print("📊 UNIVARIATE ANALYSIS")
        print("="*70)
        
        numeric_cols = [col for col in self.numeric_columns if col != self.target_column]
        
        # 1. Histograms for all numeric features
        print("\n1. DISTRIBUTION ANALYSIS (Histograms)")
        n_cols = len(numeric_cols)
        n_rows = (n_cols + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, n_rows * 4))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            self.df[col].hist(bins=30, ax=ax, color='skyblue', edgecolor='black', alpha=0.7)
            ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
            
            # Add mean and median lines
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
            ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
            ax.legend()
        
        # Hide unused subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/univariate_histograms.png', dpi=300, bbox_inches='tight')
        print("✅ Histograms saved as 'univariate_histograms.png'")
        plt.show()
        
        # 2. Box plots for outlier detection
        print("\n2. OUTLIER DETECTION (Box Plots)")
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, n_rows * 4))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            self.df.boxplot(column=col, ax=ax, patch_artist=True,
                           boxprops=dict(facecolor='lightblue', color='blue'),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='blue'),
                           capprops=dict(color='blue'))
            ax.set_title(f'Box Plot: {col}', fontsize=12, fontweight='bold')
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/univariate_boxplots.png', dpi=300, bbox_inches='tight')
        print("✅ Box plots saved as 'univariate_boxplots.png'")
        plt.show()
        
        # 3. Density plots (KDE)
        print("\n3. DENSITY PLOTS (Kernel Density Estimation)")
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, n_rows * 4))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            self.df[col].plot(kind='density', ax=ax, color='purple', linewidth=2)
            ax.set_title(f'Density Plot: {col}', fontsize=12, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('Density')
            ax.grid(True, alpha=0.3)
            ax.fill_between(self.df[col].plot(kind='density').get_lines()[0].get_xdata(),
                           self.df[col].plot(kind='density').get_lines()[0].get_ydata(),
                           alpha=0.3, color='purple')
        
        # Hide unused subplots
        for idx in range(n_cols, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/univariate_density.png', dpi=300, bbox_inches='tight')
        print("✅ Density plots saved as 'univariate_density.png'")
        plt.show()
        
        # 4. Summary statistics table
        print("\n4. SUMMARY STATISTICS:")
        stats_df = pd.DataFrame({
            'Mean': self.df[numeric_cols].mean(),
            'Median': self.df[numeric_cols].median(),
            'Std Dev': self.df[numeric_cols].std(),
            'Min': self.df[numeric_cols].min(),
            'Max': self.df[numeric_cols].max(),
            'Skewness': self.df[numeric_cols].skew(),
            'Kurtosis': self.df[numeric_cols].kurtosis()
        })
        print(stats_df.round(2))
    
    def bivariate_analysis(self):
        """Perform bivariate analysis to explore relationships between variables."""
        print("\n" + "="*70)
        print("📊 BIVARIATE ANALYSIS")
        print("="*70)
        
        numeric_cols = [col for col in self.numeric_columns if col != self.target_column]
        
        # 1. Correlation Matrix
        print("\n1. CORRELATION MATRIX")
        correlation_matrix = self.df[self.numeric_columns].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   fmt='.2f', vmin=-1, vmax=1)
        plt.title('Correlation Matrix Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/bivariate_correlation.png', dpi=300, bbox_inches='tight')
        print("✅ Correlation matrix saved as 'bivariate_correlation.png'")
        plt.show()
        
        # Print highly correlated pairs
        print("\n📊 Highly Correlated Feature Pairs (|correlation| > 0.5):")
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if abs(correlation_matrix.iloc[i, j]) > 0.5:
                    print(f"   {correlation_matrix.columns[i]} <-> {correlation_matrix.columns[j]}: "
                          f"{correlation_matrix.iloc[i, j]:.3f}")
        
        # 2. Feature vs Target (Outcome)
        if self.target_column in self.df.columns:
            print(f"\n2. FEATURE DISTRIBUTIONS BY TARGET ({self.target_column})")
            
            n_cols = len(numeric_cols)
            n_rows = (n_cols + 1) // 2
            
            fig, axes = plt.subplots(n_rows, 2, figsize=(16, n_rows * 4))
            axes = axes.flatten() if n_cols > 1 else [axes]
            
            for idx, col in enumerate(numeric_cols):
                ax = axes[idx]
                
                # Create overlapping histograms
                for outcome in sorted(self.df[self.target_column].unique()):
                    data = self.df[self.df[self.target_column] == outcome][col]
                    ax.hist(data, bins=20, alpha=0.6, label=f'{self.target_column}={outcome}',
                           edgecolor='black')
                
                ax.set_title(f'{col} Distribution by {self.target_column}', 
                           fontsize=12, fontweight='bold')
                ax.set_xlabel(col)
                ax.set_ylabel('Frequency')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            # Hide unused subplots
            for idx in range(n_cols, len(axes)):
                axes[idx].axis('off')
            
            plt.tight_layout()
            plt.savefig('Data Science/matplotlib/bivariate_target_distributions.png', 
                       dpi=300, bbox_inches='tight')
            print("✅ Target distributions saved as 'bivariate_target_distributions.png'")
            plt.show()
        
        # 3. Pair Plot (Sample of key features)
        print("\n3. PAIR PLOT (Key Features)")
        key_features = numeric_cols[:4] + [self.target_column]  # Top 4 features + target
        
        if len(key_features) > 1:
            pairplot = sns.pairplot(self.df[key_features], hue=self.target_column,
                                   diag_kind='kde', plot_kws={'alpha': 0.6},
                                   palette='Set1')
            pairplot.fig.suptitle('Pair Plot of Key Features', y=1.02, fontsize=16, fontweight='bold')
            plt.savefig('Data Science/matplotlib/bivariate_pairplot.png', dpi=300, bbox_inches='tight')
            print("✅ Pair plot saved as 'bivariate_pairplot.png'")
            plt.show()
        
        # 4. Box plots by target variable
        print(f"\n4. BOX PLOTS BY TARGET ({self.target_column})")
        
        n_cols_bp = len(numeric_cols)
        n_rows_bp = (n_cols_bp + 2) // 3
        
        fig, axes = plt.subplots(n_rows_bp, 3, figsize=(18, n_rows_bp * 4))
        axes = axes.flatten() if n_cols_bp > 1 else [axes]
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx]
            self.df.boxplot(column=col, by=self.target_column, ax=ax,
                          patch_artist=True, grid=True)
            ax.set_title(f'{col} by {self.target_column}', fontsize=12, fontweight='bold')
            ax.set_xlabel(self.target_column)
            ax.set_ylabel(col)
            plt.sca(ax)
            plt.xticks(rotation=0)
        
        # Hide unused subplots
        for idx in range(n_cols_bp, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('')  # Remove default title
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/bivariate_boxplots_by_target.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Box plots by target saved as 'bivariate_boxplots_by_target.png'")
        plt.show()
        
        # 5. Scatter plots - Top correlations with target
        print(f"\n5. SCATTER PLOTS - Feature vs {self.target_column}")
        
        # Get correlations with target
        target_corr = self.df[numeric_cols + [self.target_column]].corr()[self.target_column].drop(self.target_column)
        top_features = target_corr.abs().nlargest(4).index.tolist()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, feature in enumerate(top_features):
            ax = axes[idx]
            for outcome in sorted(self.df[self.target_column].unique()):
                mask = self.df[self.target_column] == outcome
                ax.scatter(self.df[mask][feature], self.df[mask][self.target_column],
                         alpha=0.5, label=f'{self.target_column}={outcome}', s=50)
            
            ax.set_xlabel(feature, fontsize=11)
            ax.set_ylabel(self.target_column, fontsize=11)
            ax.set_title(f'{feature} vs {self.target_column} (corr={target_corr[feature]:.3f})',
                       fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Data Science/matplotlib/bivariate_scatter.png', dpi=300, bbox_inches='tight')
        print("✅ Scatter plots saved as 'bivariate_scatter.png'")
        plt.show()
    
    def generate_eda_report(self):
        """Generate comprehensive EDA report."""
        print("\n" + "="*70)
        print("📋 EXPLORATORY DATA ANALYSIS REPORT")
        print("="*70)
        
        print("\n1. DATASET OVERVIEW:")
        print(f"   Total Rows: {len(self.df)}")
        print(f"   Total Columns: {len(self.df.columns)}")
        print(f"   Numeric Columns: {len(self.numeric_columns)}")
        print(f"   Categorical Columns: {len(self.categorical_columns)}")
        
        print("\n2. DATA QUALITY:")
        print(f"   Missing Values: {self.df.isnull().sum().sum()}")
        print(f"   Duplicate Rows: {self.df.duplicated().sum()}")
        
        print("\n3. TARGET VARIABLE ANALYSIS:")
        if self.target_column in self.df.columns:
            value_counts = self.df[self.target_column].value_counts()
            for val, count in value_counts.items():
                print(f"   Class {val}: {count} samples ({count/len(self.df)*100:.2f}%)")
        
        print("\n4. KEY INSIGHTS:")
        # Calculate correlation with target
        if self.target_column in self.df.columns:
            numeric_cols = [col for col in self.numeric_columns if col != self.target_column]
            target_corr = self.df[numeric_cols + [self.target_column]].corr()[self.target_column].drop(self.target_column)
            
            print(f"\n   Top 3 Features Correlated with {self.target_column}:")
            for feature, corr in target_corr.abs().nlargest(3).items():
                print(f"   - {feature}: {target_corr[feature]:.3f}")
        
        print("\n5. VISUALIZATIONS CREATED:")
        print("   ✅ univariate_histograms.png - Distribution analysis")
        print("   ✅ univariate_boxplots.png - Outlier detection")
        print("   ✅ univariate_density.png - Density plots")
        print("   ✅ bivariate_correlation.png - Correlation matrix")
        print("   ✅ bivariate_target_distributions.png - Feature by target")
        print("   ✅ bivariate_pairplot.png - Pair plot")
        print("   ✅ bivariate_boxplots_by_target.png - Box plots by target")
        print("   ✅ bivariate_scatter.png - Scatter plots")
        
        print("\n6. NEXT STEPS:")
        print("   📊 Feature Engineering")
        print("   📊 Feature Selection")
        print("   📊 Model Training")
        print("   📊 Model Evaluation")
        
        print("\n" + "="*70)
    
    def run_complete_eda(self):
        """Execute the complete EDA pipeline."""
        print("\n" + "🔍 "*25)
        print("EXPLORATORY DATA ANALYSIS: DIABETES PREDICTION")
        print("🔍 "*25)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Data preprocessing
        self.data_preprocessing()
        
        # Step 3: Handle categorical data
        self.handle_categorical_data()
        
        # Step 4: Univariate analysis
        self.univariate_analysis()
        
        # Step 5: Bivariate analysis
        self.bivariate_analysis()
        
        # Step 6: Generate report
        self.generate_eda_report()
        
        print("\n" + "✅ "*25)
        print("EXPLORATORY DATA ANALYSIS COMPLETED!")
        print("✅ "*25 + "\n")
        
        return True


def main():
    """Main function to run the EDA pipeline."""
    # File path
    filepath = 'Data Science/matplotlib/Diabetes.csv'
    
    # Create EDA analyzer
    eda = DiabetesEDA(filepath)
    
    # Run complete EDA
    eda.run_complete_eda()


if __name__ == "__main__":
    main()
