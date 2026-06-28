"""
Classification Project 2: Diabetes Prediction
Dataset: PIMA Indians Diabetes Dataset

Tasks:
1. Load data into DataFrame
2. Perform Data Preprocessing
3. Perform Exploratory Data Analysis
4. Build models using Logistic Regression and K-Nearest Neighbors
5. Evaluate using appropriate metrics

Author: Data Science Team
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class DiabetesPrediction:
    """Complete diabetes prediction pipeline using Logistic Regression and KNN."""
    
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.df_original = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.scaler = StandardScaler()
        self.lr_model = None
        self.knn_model = None
        self.feature_columns = []
        self.target_column = 'Outcome'

    
    def load_data(self):
        """Load the PIMA Indians diabetes dataset."""
        try:
            self.df = pd.read_csv(self.filepath)
            self.df_original = self.df.copy()
            
            print("="*70)
            print("✅ DATA LOADED SUCCESSFULLY")
            print("="*70)
            print(f"Dataset Shape: {self.df.shape}")
            print(f"Rows: {self.df.shape[0]} | Columns: {self.df.shape[1]}")
            print(f"\nColumns: {list(self.df.columns)}")
            print("\n📊 First 5 Rows:")
            print(self.df.head())
            print("\n📋 Data Info:")
            print(self.df.info())
            
            return True
        except FileNotFoundError:
            print(f"❌ File '{self.filepath}' not found.")
            print("Using existing Diabetes.csv from matplotlib folder...")
            self.filepath = 'Data Science/matplotlib/Diabetes.csv'
            return self.load_data()
        except Exception as e:
            print(f"❌ Error: {e}")
            return False

    
    def data_preprocessing(self):
        """Perform comprehensive data preprocessing."""
        print("\n" + "="*70)
        print("🔧 DATA PREPROCESSING")
        print("="*70)
        
        # 1. Missing values
        print("\n1. MISSING VALUES:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"Missing values:\n{missing[missing > 0]}")
        else:
            print("   ✅ No missing values")
        
        # 2. Handle zero values (biological impossibilities)
        print("\n2. ZERO VALUES (Biological Impossibilities):")
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        for col in zero_cols:
            if col in self.df.columns:
                zero_count = (self.df[col] == 0).sum()
                if zero_count > 0:
                    print(f"   {col}: {zero_count} zeros ({zero_count/len(self.df)*100:.2f}%)")
                    self.df[col] = self.df[col].replace(0, np.nan)
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)
                    print(f"   ✅ Replaced with median: {median_val:.2f}")
        
        # 3. Duplicates
        print("\n3. DUPLICATE ROWS:")
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates()
            print(f"   ✅ Removed {duplicates} duplicates")
        else:
            print("   ✅ No duplicates")
        
        # 4. Statistical summary
        print("\n4. STATISTICAL SUMMARY:")
        print(self.df.describe())
        
        print("\n✅ Preprocessing completed!")
        print(f"Final shape: {self.df.shape}")

    
    def exploratory_data_analysis(self):
        """Perform EDA with visualizations."""
        print("\n" + "="*70)
        print("📊 EXPLORATORY DATA ANALYSIS")
        print("="*70)
        
        # Target distribution
        print("\n1. TARGET VARIABLE DISTRIBUTION:")
        print(self.df[self.target_column].value_counts())
        print(f"\nClass distribution:")
        for val, count in self.df[self.target_column].value_counts().items():
            print(f"   Class {val}: {count} ({count/len(self.df)*100:.2f}%)")
        
        # Correlation matrix
        print("\n2. CORRELATION ANALYSIS")
        plt.figure(figsize=(12, 10))
        correlation = self.df.corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0,
                   fmt='.2f', square=True, linewidths=1)
        plt.title('Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/diabetes_correlation.png', 
                   dpi=300, bbox_inches='tight')
        print("✅ Correlation matrix saved")
        plt.show()
        
        # Feature distributions by outcome
        print("\n3. FEATURE DISTRIBUTIONS BY OUTCOME")
        features = [col for col in self.df.columns if col != self.target_column]
        n_features = len(features)
        n_rows = (n_features + 2) // 3
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, n_rows * 4))
        axes = axes.flatten()
        
        for idx, col in enumerate(features):
            ax = axes[idx]
            for outcome in sorted(self.df[self.target_column].unique()):
                data = self.df[self.df[self.target_column] == outcome][col]
                ax.hist(data, bins=20, alpha=0.6, 
                       label=f'Outcome={outcome}', edgecolor='black')
            ax.set_xlabel(col)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{col} by Outcome', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/diabetes_distributions.png',
                   dpi=300, bbox_inches='tight')
        print("✅ Distribution plots saved")
        plt.show()

    
    def prepare_data(self):
        """Prepare data for modeling."""
        print("\n" + "="*70)
        print("🔧 DATA PREPARATION")
        print("="*70)
        
        # Define features and target
        self.feature_columns = [col for col in self.df.columns if col != self.target_column]
        X = self.df[self.feature_columns]
        y = self.df[self.target_column]
        
        print(f"\nFeatures: {self.feature_columns}")
        print(f"Target: {self.target_column}")
        print(f"\nX shape: {X.shape}")
        print(f"y shape: {y.shape}")
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTraining set: {self.X_train.shape[0]} samples")
        print(f"Testing set: {self.X_test.shape[0]} samples")
        
        # Feature scaling
        print("\n🔧 Applying feature scaling (StandardScaler)...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("✅ Data preparation completed!")

    
    def build_logistic_regression(self):
        """Build and train Logistic Regression model."""
        print("\n" + "="*70)
        print("🤖 LOGISTIC REGRESSION MODEL")
        print("="*70)
        
        # Train model
        self.lr_model = LogisticRegression(random_state=42, max_iter=1000)
        self.lr_model.fit(self.X_train_scaled, self.y_train)
        
        print("✅ Model trained successfully!")
        
        # Model coefficients
        print("\n📊 Model Coefficients:")
        for feature, coef in zip(self.feature_columns, self.lr_model.coef_[0]):
            print(f"   {feature}: {coef:.4f}")
        print(f"   Intercept: {self.lr_model.intercept_[0]:.4f}")
        
        return self.lr_model
    
    def build_knn(self):
        """Build and train K-Nearest Neighbors model with hyperparameter tuning."""
        print("\n" + "="*70)
        print("🤖 K-NEAREST NEIGHBORS MODEL")
        print("="*70)
        
        # Find optimal k using GridSearchCV
        print("\n🔍 Finding optimal k value...")
        param_grid = {'n_neighbors': range(1, 31)}
        knn_cv = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, 
                             scoring='accuracy', n_jobs=-1)
        knn_cv.fit(self.X_train_scaled, self.y_train)
        
        optimal_k = knn_cv.best_params_['n_neighbors']
        print(f"✅ Optimal k: {optimal_k}")
        print(f"   Best CV Score: {knn_cv.best_score_:.4f}")
        
        # Train final model with optimal k
        self.knn_model = KNeighborsClassifier(n_neighbors=optimal_k)
        self.knn_model.fit(self.X_train_scaled, self.y_train)
        
        print("✅ Model trained successfully!")
        
        return self.knn_model

    
    def evaluate_model(self, model, model_name, X_test, y_test):
        """Evaluate model using comprehensive metrics."""
        print(f"\n{'='*70}")
        print(f"📊 {model_name.upper()} - EVALUATION METRICS")
        print(f"{'='*70}")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"\n1. CLASSIFICATION METRICS:")
        print(f"   Accuracy:  {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        
        # ROC-AUC
        if y_pred_proba is not None:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            print(f"   ROC-AUC:   {roc_auc:.4f}")
        
        # Confusion Matrix
        print(f"\n2. CONFUSION MATRIX:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        print(f"\n   True Negatives:  {cm[0,0]}")
        print(f"   False Positives: {cm[0,1]}")
        print(f"   False Negatives: {cm[1,0]}")
        print(f"   True Positives:  {cm[1,1]}")
        
        # Classification Report
        print(f"\n3. DETAILED CLASSIFICATION REPORT:")
        print(classification_report(y_test, y_pred))
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc if y_pred_proba is not None else None,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

    
    def visualize_results(self, lr_results, knn_results):
        """Create comprehensive visualizations of model results."""
        print("\n" + "="*70)
        print("📊 GENERATING VISUALIZATIONS")
        print("="*70)
        
        fig = plt.figure(figsize=(18, 12))
        
        # Confusion Matrices
        ax1 = plt.subplot(2, 3, 1)
        sns.heatmap(lr_results['confusion_matrix'], annot=True, fmt='d', 
                   cmap='Blues', cbar=False, ax=ax1)
        ax1.set_title('Logistic Regression\nConfusion Matrix', fontweight='bold')
        ax1.set_ylabel('Actual')
        ax1.set_xlabel('Predicted')
        
        ax2 = plt.subplot(2, 3, 2)
        sns.heatmap(knn_results['confusion_matrix'], annot=True, fmt='d',
                   cmap='Greens', cbar=False, ax=ax2)
        ax2.set_title('K-Nearest Neighbors\nConfusion Matrix', fontweight='bold')
        ax2.set_ylabel('Actual')
        ax2.set_xlabel('Predicted')
        
        # ROC Curves
        ax3 = plt.subplot(2, 3, 3)
        if lr_results['y_pred_proba'] is not None:
            fpr_lr, tpr_lr, _ = roc_curve(self.y_test, lr_results['y_pred_proba'])
            ax3.plot(fpr_lr, tpr_lr, 'b-', linewidth=2, 
                    label=f'LR (AUC={lr_results["roc_auc"]:.3f})')
        
        if knn_results['y_pred_proba'] is not None:
            fpr_knn, tpr_knn, _ = roc_curve(self.y_test, knn_results['y_pred_proba'])
            ax3.plot(fpr_knn, tpr_knn, 'g-', linewidth=2,
                    label=f'KNN (AUC={knn_results["roc_auc"]:.3f})')
        
        ax3.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random')
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate')
        ax3.set_title('ROC Curves Comparison', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Metrics Comparison
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        lr_scores = [lr_results['accuracy'], lr_results['precision'], 
                    lr_results['recall'], lr_results['f1']]
        knn_scores = [knn_results['accuracy'], knn_results['precision'],
                     knn_results['recall'], knn_results['f1']]
        
        ax4 = plt.subplot(2, 3, 4)
        x = np.arange(len(metrics))
        width = 0.35
        ax4.bar(x - width/2, lr_scores, width, label='Logistic Regression', color='skyblue')
        ax4.bar(x + width/2, knn_scores, width, label='KNN', color='lightgreen')
        ax4.set_ylabel('Score')
        ax4.set_title('Metrics Comparison', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(metrics, rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig('Data Science/Regression_and_Classification/diabetes_model_comparison.png',
                   dpi=300, bbox_inches='tight')
        print("✅ Model comparison plots saved")
        plt.show()

    
    def compare_models(self, lr_results, knn_results):
        """Compare both models and provide recommendations."""
        print("\n" + "="*70)
        print("🏆 MODEL COMPARISON & RECOMMENDATION")
        print("="*70)
        
        comparison = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Logistic Regression': [
                lr_results['accuracy'],
                lr_results['precision'],
                lr_results['recall'],
                lr_results['f1'],
                lr_results['roc_auc'] if lr_results['roc_auc'] else 0
            ],
            'KNN': [
                knn_results['accuracy'],
                knn_results['precision'],
                knn_results['recall'],
                knn_results['f1'],
                knn_results['roc_auc'] if knn_results['roc_auc'] else 0
            ]
        })
        
        comparison['Winner'] = comparison.apply(
            lambda row: 'LR' if row['Logistic Regression'] > row['KNN'] 
            else ('KNN' if row['KNN'] > row['Logistic Regression'] else 'Tie'), 
            axis=1
        )
        
        print("\n📊 DETAILED COMPARISON:")
        print(comparison.to_string(index=False))
        
        # Overall recommendation
        lr_wins = (comparison['Winner'] == 'LR').sum()
        knn_wins = (comparison['Winner'] == 'KNN').sum()
        
        print(f"\n🏆 RECOMMENDATION:")
        if lr_wins > knn_wins:
            print("   ✅ Logistic Regression is the BETTER model")
            print(f"   Wins: {lr_wins}/{len(comparison)} metrics")
        elif knn_wins > lr_wins:
            print("   ✅ K-Nearest Neighbors is the BETTER model")
            print(f"   Wins: {knn_wins}/{len(comparison)} metrics")
        else:
            print("   Both models perform similarly")
        
        return comparison

    
    def run_complete_pipeline(self):
        """Execute the complete diabetes prediction pipeline."""
        print("\n" + "🔍 "*25)
        print("DIABETES PREDICTION: CLASSIFICATION MODELS")
        print("🔍 "*25)
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Preprocessing
        self.data_preprocessing()
        
        # Step 3: EDA
        self.exploratory_data_analysis()
        
        # Step 4: Prepare data
        self.prepare_data()
        
        # Step 5: Build Logistic Regression
        self.build_logistic_regression()
        lr_results = self.evaluate_model(
            self.lr_model, 
            "Logistic Regression",
            self.X_test_scaled,
            self.y_test
        )
        
        # Step 6: Build KNN
        self.build_knn()
        knn_results = self.evaluate_model(
            self.knn_model,
            "K-Nearest Neighbors",
            self.X_test_scaled,
            self.y_test
        )
        
        # Step 7: Visualize results
        self.visualize_results(lr_results, knn_results)
        
        # Step 8: Compare models
        self.compare_models(lr_results, knn_results)
        
        print("\n" + "✅ "*25)
        print("DIABETES PREDICTION PIPELINE COMPLETED!")
        print("✅ "*25 + "\n")
        
        return True


def main():
    """Main function to run the diabetes prediction pipeline."""
    filepath = 'Data Science/Regression_and_Classification/diabetes.csv'
    
    diabetes_model = DiabetesPrediction(filepath)
    diabetes_model.run_complete_pipeline()


if __name__ == "__main__":
    main()
