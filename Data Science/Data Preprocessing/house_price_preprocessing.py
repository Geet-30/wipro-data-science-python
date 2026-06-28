"""
Data Preprocessing Project: House Price Prediction
Dataset: melb_data.csv (Melbourne Housing Dataset)

Tasks:
1. Load data into DataFrame
2. Handle inappropriate data
3. Handle missing data
4. Handle categorical data

Author: Data Science Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class HousePricePreprocessor:
    """Comprehensive data preprocessing for house price prediction."""
    
    def __init__(self, filepath):
        """
        Initialize the preprocessor.
        
        Args:
            filepath (str): Path to the CSV file
        """
        self.filepath = filepath
        self.df = None
        self.df_original = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.label_encoders = {}
        
    def load_data(self):
        """Load the dataset into a pandas DataFrame."""
        try:
            self.df = pd.read_csv(self.filepath)
            self.df_original = self.df.copy()  # Keep original for comparison
            
            print("="*70)
            print("✅ DATA LOADED SUCCESSFULLY")
            print("="*70)
            print(f"Dataset Shape: {self.df.shape}")
            print(f"Rows: {self.df.shape[0]} | Columns: {self.df.shape[1]}")
            print(f"\nColumns: {list(self.df.columns)}")
            
            return True
        
        except FileNotFoundError:
            print(f"❌ Error: File '{self.filepath}' not found.")
            print("Please download melb_data.csv from Kaggle and place it in the same directory.")
            return False
        
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def explore_data(self):
        """Explore the dataset to understand its structure."""
        print("\n" + "="*70)
        print("📊 DATA EXPLORATION")
        print("="*70)
        
        # Display first few rows
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        # Data types
        print("\n" + "-"*70)
        print("Data Types:")
        print(self.df.dtypes)
        
        # Basic statistics
        print("\n" + "-"*70)
        print("Statistical Summary:")
        print(self.df.describe())
        
        # Missing values
        print("\n" + "-"*70)
        print("Missing Values Count:")
        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Percentage': missing_percent.values
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        print(missing_df.to_string(index=False))
        
        if len(missing_df) == 0:
            print("No missing values found!")
        
        # Identify column types
        self.numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\n📈 Numeric Columns ({len(self.numeric_columns)}): {self.numeric_columns}")
        print(f"📝 Categorical Columns ({len(self.categorical_columns)}): {self.categorical_columns}")
    
    def handle_inappropriate_data(self):
        """Handle inappropriate or invalid data entries."""
        print("\n" + "="*70)
        print("🔧 HANDLING INAPPROPRIATE DATA")
        print("="*70)
        
        initial_rows = len(self.df)
        
        # Remove duplicate rows
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            print(f"✅ Removed {duplicates} duplicate rows")
        else:
            print("✅ No duplicate rows found")
        
        # Check for negative values in price (target variable)
        if 'Price' in self.df.columns:
            negative_prices = (self.df['Price'] < 0).sum()
            if negative_prices > 0:
                self.df = self.df[self.df['Price'] >= 0]
                print(f"✅ Removed {negative_prices} rows with negative prices")
            else:
                print("✅ No negative prices found")
        
        # Check for unrealistic values
        if 'Bedroom2' in self.df.columns:
            # Remove houses with more than 10 bedrooms (likely data entry errors)
            unrealistic_bedrooms = (self.df['Bedroom2'] > 10).sum()
            if unrealistic_bedrooms > 0:
                self.df = self.df[self.df['Bedroom2'] <= 10]
                print(f"✅ Removed {unrealistic_bedrooms} rows with unrealistic bedroom count (>10)")
        
        # Check for zero or negative rooms
        for col in ['Rooms', 'Bedroom2', 'Bathroom']:
            if col in self.df.columns:
                invalid = (self.df[col] <= 0).sum()
                if invalid > 0:
                    self.df = self.df[self.df[col] > 0]
                    print(f"✅ Removed {invalid} rows with invalid {col} values (<=0)")
        
        # Remove rows with missing target variable (Price)
        if 'Price' in self.df.columns:
            missing_target = self.df['Price'].isnull().sum()
            if missing_target > 0:
                self.df = self.df[self.df['Price'].notna()]
                print(f"✅ Removed {missing_target} rows with missing Price (target variable)")
        
        rows_removed = initial_rows - len(self.df)
        print(f"\n📊 Total rows removed: {rows_removed}")
        print(f"📊 Remaining rows: {len(self.df)}")
    
    def handle_missing_data(self):
        """Handle missing values using appropriate strategies."""
        print("\n" + "="*70)
        print("🔧 HANDLING MISSING DATA")
        print("="*70)
        
        # Strategy 1: Drop columns with too many missing values (>50%)
        threshold = 0.5
        missing_ratio = self.df.isnull().sum() / len(self.df)
        cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()
        
        if cols_to_drop:
            self.df = self.df.drop(columns=cols_to_drop)
            print(f"✅ Dropped columns with >{threshold*100}% missing values: {cols_to_drop}")
        else:
            print(f"✅ No columns with >{threshold*100}% missing values")
        
        # Strategy 2: Fill numeric missing values with median
        numeric_cols_with_missing = self.df[self.numeric_columns].columns[
            self.df[self.numeric_columns].isnull().any()
        ].tolist()
        
        if numeric_cols_with_missing:
            print(f"\n📊 Imputing numeric columns with median:")
            for col in numeric_cols_with_missing:
                missing_count = self.df[col].isnull().sum()
                median_value = self.df[col].median()
                self.df[col].fillna(median_value, inplace=True)
                print(f"   - {col}: {missing_count} values filled with median ({median_value:.2f})")
        
        # Strategy 3: Fill categorical missing values with mode or 'Unknown'
        categorical_cols_with_missing = self.df[self.categorical_columns].columns[
            self.df[self.categorical_columns].isnull().any()
        ].tolist()
        
        if categorical_cols_with_missing:
            print(f"\n📝 Imputing categorical columns:")
            for col in categorical_cols_with_missing:
                missing_count = self.df[col].isnull().sum()
                mode_value = self.df[col].mode()
                
                if len(mode_value) > 0:
                    self.df[col].fillna(mode_value[0], inplace=True)
                    print(f"   - {col}: {missing_count} values filled with mode ('{mode_value[0]}')")
                else:
                    self.df[col].fillna('Unknown', inplace=True)
                    print(f"   - {col}: {missing_count} values filled with 'Unknown'")
        
        # Verify no missing values remain
        remaining_missing = self.df.isnull().sum().sum()
        print(f"\n✅ Missing values remaining: {remaining_missing}")
    
    def handle_categorical_data(self):
        """Encode categorical variables for machine learning."""
        print("\n" + "="*70)
        print("🔧 HANDLING CATEGORICAL DATA")
        print("="*70)
        
        # Update categorical columns list (some may have been dropped)
        self.categorical_columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
        if not self.categorical_columns:
            print("✅ No categorical columns to encode")
            return
        
        print(f"\nCategorical columns to encode: {self.categorical_columns}")
        
        # Strategy: Label Encoding for ordinal data, One-Hot for nominal
        # For simplicity, we'll use Label Encoding for all
        
        for col in self.categorical_columns:
            unique_values = self.df[col].nunique()
            print(f"\n📝 Encoding '{col}' ({unique_values} unique values)")
            
            # If too many unique values, consider dropping or using target encoding
            if unique_values > 50:
                print(f"   ⚠️  Warning: High cardinality ({unique_values} values)")
                print(f"   💡 Consider dropping this column or using target encoding")
                
                # Option: Drop high cardinality columns
                # self.df = self.df.drop(columns=[col])
                # print(f"   ✅ Dropped high cardinality column: {col}")
                # continue
            
            # Label Encoding
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.label_encoders[col] = le
            
            print(f"   ✅ Label encoded: {col}")
            print(f"   📊 Encoded range: 0 to {self.df[col].max()}")
        
        print(f"\n✅ All categorical variables encoded successfully!")
    
    def visualize_preprocessing_impact(self):
        """Visualize the impact of preprocessing on the dataset."""
        print("\n" + "="*70)
        print("📊 VISUALIZATION: PREPROCESSING IMPACT")
        print("="*70)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Data shape comparison
        ax1 = axes[0, 0]
        categories = ['Original', 'After Preprocessing']
        rows = [self.df_original.shape[0], self.df.shape[0]]
        cols = [self.df_original.shape[1], self.df.shape[1]]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax1.bar(x - width/2, rows, width, label='Rows', color='skyblue')
        ax1.bar(x + width/2, cols, width, label='Columns', color='lightcoral')
        ax1.set_ylabel('Count')
        ax1.set_title('Dataset Shape: Before vs After', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Missing values comparison
        ax2 = axes[0, 1]
        original_missing = self.df_original.isnull().sum().sum()
        processed_missing = self.df.isnull().sum().sum()
        
        ax2.bar(['Original', 'After Preprocessing'], 
                [original_missing, processed_missing],
                color=['coral', 'lightgreen'])
        ax2.set_ylabel('Missing Values Count')
        ax2.set_title('Missing Values: Before vs After', fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. Price distribution (if Price column exists)
        if 'Price' in self.df.columns:
            ax3 = axes[1, 0]
            self.df['Price'].hist(bins=50, ax=ax3, color='purple', alpha=0.7, edgecolor='black')
            ax3.set_xlabel('Price')
            ax3.set_ylabel('Frequency')
            ax3.set_title('Price Distribution After Preprocessing', fontweight='bold')
            ax3.grid(axis='y', alpha=0.3)
        
        # 4. Data type distribution
        ax4 = axes[1, 1]
        dtypes_after = self.df.dtypes.value_counts()
        colors_pie = plt.cm.Set3(range(len(dtypes_after)))
        ax4.pie(dtypes_after.values, labels=dtypes_after.index, autopct='%1.1f%%',
                startangle=90, colors=colors_pie)
        ax4.set_title('Data Types Distribution After Preprocessing', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('Data Science/Data Preprocessing/preprocessing_impact.png', dpi=300, bbox_inches='tight')
        print("✅ Visualization saved as 'preprocessing_impact.png'")
        plt.show()
    
    def save_preprocessed_data(self, output_path='Data Science/Data Preprocessing/melb_data_preprocessed.csv'):
        """Save the preprocessed dataset."""
        try:
            self.df.to_csv(output_path, index=False)
            print(f"\n✅ Preprocessed data saved to: {output_path}")
            return True
        except Exception as e:
            print(f"❌ Error saving file: {e}")
            return False
    
    def generate_preprocessing_report(self):
        """Generate a comprehensive preprocessing report."""
        print("\n" + "="*70)
        print("📋 PREPROCESSING REPORT")
        print("="*70)
        
        print("\n1. DATASET TRANSFORMATION:")
        print(f"   Original Shape: {self.df_original.shape}")
        print(f"   Final Shape: {self.df.shape}")
        print(f"   Rows Removed: {self.df_original.shape[0] - self.df.shape[0]}")
        print(f"   Columns Removed: {self.df_original.shape[1] - self.df.shape[1]}")
        
        print("\n2. MISSING DATA HANDLING:")
        original_missing = self.df_original.isnull().sum().sum()
        final_missing = self.df.isnull().sum().sum()
        print(f"   Original Missing Values: {original_missing}")
        print(f"   Final Missing Values: {final_missing}")
        print(f"   Missing Values Handled: {original_missing - final_missing}")
        
        print("\n3. CATEGORICAL DATA ENCODING:")
        print(f"   Columns Encoded: {len(self.label_encoders)}")
        print(f"   Encoding Method: Label Encoding")
        
        print("\n4. DATA QUALITY:")
        print(f"   Duplicate Rows: Removed")
        print(f"   Invalid Values: Removed")
        print(f"   Data Types: Appropriate for ML")
        
        print("\n5. READY FOR:")
        print("   ✅ Machine Learning Model Training")
        print("   ✅ Feature Engineering")
        print("   ✅ Exploratory Data Analysis")
        print("   ✅ Statistical Modeling")
        
        print("\n" + "="*70)
    
    def run_full_preprocessing(self):
        """Execute the complete preprocessing pipeline."""
        print("\n" + "🚀 "*25)
        print("STARTING COMPREHENSIVE DATA PREPROCESSING PIPELINE")
        print("🚀 "*25)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Explore data
        self.explore_data()
        
        # Step 3: Handle inappropriate data
        self.handle_inappropriate_data()
        
        # Step 4: Handle missing data
        self.handle_missing_data()
        
        # Step 5: Handle categorical data
        self.handle_categorical_data()
        
        # Step 6: Visualize impact
        self.visualize_preprocessing_impact()
        
        # Step 7: Save preprocessed data
        self.save_preprocessed_data()
        
        # Step 8: Generate report
        self.generate_preprocessing_report()
        
        print("\n" + "✅ "*25)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("✅ "*25 + "\n")
        
        return True


def main():
    """Main function to run the preprocessing pipeline."""
    # File path
    filepath = 'Data Science/Data Preprocessing/melb_data.csv'
    
    # Create preprocessor instance
    preprocessor = HousePricePreprocessor(filepath)
    
    # Run full preprocessing pipeline
    preprocessor.run_full_preprocessing()


if __name__ == "__main__":
    main()
