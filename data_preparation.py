"""
Data Preparation Module
Loads, cleans, and prepares student data for machine learning
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
from datetime import datetime

class DataPreparation:
    def __init__(self, csv_path='data/s1_s2_s3_to_a_level_outcomes.csv'):
        self.csv_path = csv_path
        self.df = None
        self.X = None
        self.y = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.reports_dir = 'reports'
        os.makedirs(self.reports_dir, exist_ok=True)
        
    def load_data(self):
        """Load the CSV dataset"""
        print(f"\n=== LOADING DATA ===")
        print(f"Loading data from {self.csv_path}...")
        self.df = pd.read_csv(self.csv_path)
        print(f"✓ Dataset loaded successfully")
        print(f"  - Shape: {self.df.shape}")
        return self.df
    
    def check_data_quality(self):
        """Check for missing values and data types"""
        print(f"\n=== DATA QUALITY CHECK ===")
        
        missing_values = self.df.isnull().sum()
        total_missing = missing_values.sum()
        
        print(f"Missing values: {total_missing}")
        if total_missing > 0:
            print("Columns with missing values:")
            print(missing_values[missing_values > 0])
        
        print(f"\nFirst 5 rows:")
        print(self.df.head())
        
        return total_missing == 0
    
    def clean_data(self):
        """Remove rows with missing values and handle outliers"""
        print(f"\n=== CLEANING DATA ===")
        
        initial_rows = len(self.df)
        
        # Remove rows with missing values
        self.df = self.df.dropna()
        removed_missing = initial_rows - len(self.df)
        print(f"✓ Removed {removed_missing} rows with missing values")
        
        # Check for outliers (scores should be 0-100)
        numeric_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        numeric_cols = [col for col in numeric_cols if col != 'student_id']
        
        before_outlier_removal = len(self.df)
        
        # Remove rows where any score is outside 0-100
        for col in numeric_cols:
            self.df = self.df[(self.df[col] >= 0) & (self.df[col] <= 100)]
        
        removed_outliers = before_outlier_removal - len(self.df)
        if removed_outliers > 0:
            print(f"✓ Removed {removed_outliers} rows with outlier values")
        
        print(f"✓ Final dataset shape: {self.df.shape}")
        
        return self.df
    
    def prepare_features_and_target(self):
        """Separate features (X) and target (y)"""
        print(f"\n=== PREPARING FEATURES AND TARGET ===")
        
        # Drop student_id and recommended_track from features
        feature_cols = [col for col in self.df.columns 
                       if col not in ['student_id', 'recommended_track']]
        
        self.X = self.df[feature_cols].copy()
        self.y = self.df['recommended_track'].copy()
        
        print(f"✓ Features prepared")
        print(f"  - Features shape: {self.X.shape}")
        
        print(f"\n✓ Target prepared")
        print(f"  - Target classes: {sorted(self.y.unique())}")
        print(f"\nClass distribution:")
        for pathway, count in self.y.value_counts().sort_index().items():
            percentage = (count / len(self.y)) * 100
            print(f"  - {pathway}: {count} ({percentage:.1f}%)")
        
        return self.X, self.y
    
    def encode_target(self):
        """Encode target variable"""
        print(f"\n=== ENCODING TARGET VARIABLE ===")
        self.y_encoded = self.label_encoder.fit_transform(self.y)
        
        print(f"✓ Target encoded successfully")
        print(f"Encoding mapping:")
        for i, class_name in enumerate(self.label_encoder.classes_):
            count = (self.y == class_name).sum()
            print(f"  {class_name} → {i} ({count} students)")
        
        return self.y_encoded
    
    def scale_features(self):
        """Normalize/scale features"""
        print(f"\n=== SCALING FEATURES ===")
        self.X_scaled = self.scaler.fit_transform(self.X)
        print(f"✓ Features scaled successfully")
        return self.X_scaled
    
    def get_prepared_data(self):
        """Get fully prepared data"""
        return self.X_scaled, self.y_encoded, self.X.columns.tolist()
    
    def save_preprocessors(self, scaler_path='models/scaler.pkl', encoder_path='models/label_encoder.pkl'):
        """Save scaler and encoder"""
        import pickle
        os.makedirs('models', exist_ok=True)
        
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✓ Scaler saved to {scaler_path}")
        
        with open(encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print(f"✓ Label encoder saved to {encoder_path}")

def main():
    """Run complete data preparation pipeline"""
    prep = DataPreparation()
    
    # Step 1: Load data
    prep.load_data()
    
    # Step 2: Check quality
    prep.check_data_quality()
    
    # Step 3: Clean data
    prep.clean_data()
    
    # Step 4: Prepare features and target
    prep.prepare_features_and_target()
    
    # Step 5: Encode target
    prep.encode_target()
    
    # Step 6: Scale features
    prep.scale_features()
    
    # Step 7: Save preprocessors
    prep.save_preprocessors()
    
    print(f"\n{'='*80}")
    print("✓ DATA PREPARATION COMPLETE")
    print(f"{'='*80}")
    
    return prep

if __name__ == '__main__':
    prep = main()