"""
Data Science Project 1: Outlier Detection

Perform outlier detection on a given dataset using multiple statistical methods:
1. IQR (Interquartile Range) Method
2. Z-Score Method
3. Visualization using Box Plots

Usage:
    python project1_outlier_detection.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


class OutlierDetector:
    """Detect outliers in a dataset using multiple statistical methods."""
    
    def __init__(self, dataframe):
        """
        Initialize the outlier detector.
        
        Args:
            dataframe (pd.DataFrame): The dataset to analyze
        """
        self.df = dataframe
        self.outliers_iqr = {}
        self.outliers_zscore = {}
    
    def detect_outliers_iqr(self, column, threshold=1.5):
        """
        Detect outliers using the IQR (Interquartile Range) method.
        
        Args:
            column (str): Column name to check for outliers
            threshold (float): IQR multiplier (default: 1.5)
        
        Returns:
            pd.Series: Boolean series indicating outliers
        """
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        # Define outlier bounds
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        # Find outliers
        outliers = (self.df[column] < lower_bound) | (self.df[column] > upper_bound)
        
        # Store results
        self.outliers_iqr[column] = {
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_indices': self.df[outliers].index.tolist(),
            'outlier_values': self.df[column][outliers].tolist(),
            'count': outliers.sum()
        }
        
        return outliers
    
    def detect_outliers_zscore(self, column, threshold=3):
        """
        Detect outliers using the Z-Score method.
        
        Args:
            column (str): Column name to check for outliers
            threshold (float): Z-score threshold (default: 3)
        
        Returns:
            pd.Series: Boolean series indicating outliers
        """
        z_scores = np.abs(stats.zscore(self.df[column].dropna()))
        outliers = pd.Series([False] * len(self.df), index=self.df.index)
        outliers[self.df[column].notna()] = z_scores > threshold
        
        # Store results
        self.outliers_zscore[column] = {
            'threshold': threshold,
            'outlier_indices': self.df[outliers].index.tolist(),
            'outlier_values': self.df[column][outliers].tolist(),
            'z_scores': z_scores[z_scores > threshold].tolist(),
            'count': outliers.sum()
        }
        
        return outliers
    
    def display_outlier_summary(self, column, method='iqr'):
        """
        Display a summary of detected outliers.
        
        Args:
            column (str): Column name
            method (str): Detection method ('iqr' or 'zscore')
        """
        print(f"\n{'='*60}")
        print(f"Outlier Detection Summary: {column}")
        print(f"Method: {method.upper()}")
        print(f"{'='*60}")
        
        if method == 'iqr':
            info = self.outliers_iqr.get(column, {})
            print(f"Q1 (25th percentile): {info.get('Q1', 'N/A'):.2f}")
            print(f"Q3 (75th percentile): {info.get('Q3', 'N/A'):.2f}")
            print(f"IQR: {info.get('IQR', 'N/A'):.2f}")
            print(f"Lower Bound: {info.get('lower_bound', 'N/A'):.2f}")
            print(f"Upper Bound: {info.get('upper_bound', 'N/A'):.2f}")
        elif method == 'zscore':
            info = self.outliers_zscore.get(column, {})
            print(f"Z-Score Threshold: {info.get('threshold', 'N/A')}")
        
        count = info.get('count', 0)
        print(f"\nNumber of Outliers Detected: {count}")
        
        if count > 0:
            print(f"\nOutlier Indices: {info.get('outlier_indices', [])}")
            print(f"Outlier Values: {[f'{v:.2f}' for v in info.get('outlier_values', [])]}")
        else:
            print("\nNo outliers detected!")
        
        print(f"{'='*60}\n")
    
    def visualize_outliers(self, columns=None, figsize=(15, 5)):
        """
        Create box plots to visualize outliers.
        
        Args:
            columns (list): List of columns to visualize (None for all numeric)
            figsize (tuple): Figure size
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        num_cols = len(columns)
        fig, axes = plt.subplots(1, num_cols, figsize=figsize)
        
        if num_cols == 1:
            axes = [axes]
        
        for idx, column in enumerate(columns):
            sns.boxplot(y=self.df[column], ax=axes[idx], color='skyblue')
            axes[idx].set_title(f'Box Plot: {column}', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Values')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('Python/Data_Science/outlier_detection_boxplots.png', dpi=300, bbox_inches='tight')
        print("Box plots saved as 'outlier_detection_boxplots.png'")
        plt.show()
    
    def analyze_all_numeric_columns(self):
        """Analyze all numeric columns for outliers using both methods."""
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        print("\n" + "="*60)
        print("COMPREHENSIVE OUTLIER ANALYSIS")
        print("="*60)
        
        for column in numeric_columns:
            print(f"\n📊 Analyzing column: {column}")
            print(f"   Total values: {len(self.df[column])}")
            print(f"   Mean: {self.df[column].mean():.2f}")
            print(f"   Std Dev: {self.df[column].std():.2f}")
            
            # IQR method
            self.detect_outliers_iqr(column)
            self.display_outlier_summary(column, method='iqr')
            
            # Z-Score method
            self.detect_outliers_zscore(column)
            self.display_outlier_summary(column, method='zscore')


def load_dataset(filepath):
    """
    Load dataset from CSV file with error handling.
    
    Args:
        filepath (str): Path to the CSV file
    
    Returns:
        pd.DataFrame: Loaded dataframe or None if error
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded successfully!")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        return df
    
    except FileNotFoundError:
        print(f"❌ Error: File '{filepath}' not found.")
        return None
    
    except pd.errors.EmptyDataError:
        print(f"❌ Error: File '{filepath}' is empty.")
        return None
    
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None


def main():
    """Main function to perform outlier detection."""
    print("="*60)
    print("OUTLIER DETECTION SYSTEM")
    print("="*60)
    
    # Load dataset
    filepath = 'Python/Data_Science/datasetExample.csv'
    df = load_dataset(filepath)
    
    if df is None:
        print("\nCreating sample dataset for demonstration...")
        # Create sample dataset
        np.random.seed(42)
        df = pd.DataFrame({
            'Age': np.concatenate([np.random.normal(30, 5, 95), [80, 90, 5, 2, 100]]),
            'Salary': np.concatenate([np.random.normal(50000, 10000, 95), [150000, 200000, 10000, 5000, 250000]]),
            'Score': np.concatenate([np.random.normal(75, 10, 95), [10, 15, 99, 100, 5]])
        })
        df.to_csv(filepath, index=False)
        print(f"✅ Sample dataset created and saved to '{filepath}'")
    
    # Display basic info
    print("\n" + "="*60)
    print("DATASET PREVIEW")
    print("="*60)
    print(df.head(10))
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(df.describe())
    
    # Create outlier detector
    detector = OutlierDetector(df)
    
    # Analyze all numeric columns
    detector.analyze_all_numeric_columns()
    
    # Visualize outliers
    print("\nGenerating visualizations...")
    detector.visualize_outliers()
    
    print("\n✅ Outlier detection completed successfully!")


if __name__ == "__main__":
    main()
