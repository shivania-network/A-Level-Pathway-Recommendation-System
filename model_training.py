"""
Machine Learning Model Training
Train Random Forest and evaluate performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                            precision_recall_fscore_support)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from datetime import datetime
from data_preparation import DataPreparation

class ModelTraining:
    def __init__(self, X_scaled, y_encoded, feature_names, test_size=0.2, random_state=42):
        self.X_scaled = X_scaled
        self.y_encoded = y_encoded
        self.feature_names = feature_names
        self.test_size = test_size
        self.random_state = random_state
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.y_pred = None
        self.y_pred_proba = None
        self.reports_dir = 'reports'
        
        os.makedirs('output', exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
    
    def split_data(self):
        """Split data into train and test sets"""
        print(f"\n=== SPLITTING DATA ===")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y_encoded
        )
        
        print(f"✓ Training set size: {self.X_train.shape[0]} ({(self.X_train.shape[0]/len(self.y_encoded)*100):.1f}%)")
        print(f"✓ Test set size: {self.X_test.shape[0]} ({(self.X_test.shape[0]/len(self.y_encoded)*100):.1f}%)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_random_forest(self, n_estimators=100, max_depth=15):
        """Train Random Forest Classifier"""
        print(f"\n=== TRAINING RANDOM FOREST ===")
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("\n✓ Model training complete!")
        
        return self.model
    
    def evaluate_model(self, class_names=['STEM', 'Humanities', 'Arts']):
        """Evaluate model performance"""
        print(f"\n=== EVALUATING MODEL ===")
        
        self.y_pred = self.model.predict(self.X_test)
        self.y_pred_proba = self.model.predict_proba(self.X_test)
        
        accuracy = accuracy_score(self.y_test, self.y_pred)
        print(f"\n✓ TEST SET ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, self.y_pred, target_names=class_names))
        
        cm = confusion_matrix(self.y_test, self.y_pred)
        print(f"\nConfusion Matrix:\n{cm}")
        
        return accuracy, cm
    
    def cross_validation(self, cv=5):
        """Perform cross-validation"""
        print(f"\n=== CROSS-VALIDATION (k={cv}) ===")
        scores = cross_val_score(self.model, self.X_train, self.y_train, cv=cv, scoring='accuracy')
        print(f"Mean CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
        return scores
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        print(f"\n=== PLOTTING CONFUSION MATRIX ===")
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={'label': 'Count'},
                   xticklabels=['STEM', 'Humanities', 'Arts'],
                   yticklabels=['STEM', 'Humanities', 'Arts'], annot_kws={'size': 12})
        
        ax.set_title('Confusion Matrix - Model Predictions vs Actual', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Predicted Pathway', fontsize=12, fontweight='bold')
        ax.set_ylabel('Actual Pathway', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('output/07_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: output/07_confusion_matrix.png")
        plt.close()
    
    def plot_feature_importance(self, top_n=15):
        """Plot top N important features"""
        print(f"\n=== PLOTTING FEATURE IMPORTANCE ===")
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[-top_n:]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.barh(range(len(indices)), importances[indices], color='steelblue', edgecolor='black')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([self.feature_names[i] for i in indices])
        ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Most Important Features for Pathway Prediction', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(f'output/08_feature_importance.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: output/08_feature_importance.png")
        plt.close()
        
        print(f"\nTop 10 Most Important Features:")
        sorted_idx = np.argsort(importances)[-10:][::-1]
        for i, idx in enumerate(sorted_idx, 1):
            print(f"  {i:2d}. {self.feature_names[idx]:<35} {importances[idx]:.4f}")
    
    def save_model(self, model_path='models/pathway_model.pkl'):
        """Save trained model"""
        os.makedirs('models', exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {model_path}")
    
    def run_training_pipeline(self):
        """Run complete training pipeline"""
        os.makedirs('output', exist_ok=True)
        
        self.split_data()
        self.train_random_forest()
        accuracy, cm = self.evaluate_model()
        self.cross_validation()
        self.plot_confusion_matrix()
        self.plot_feature_importance()
        self.save_model()
        
        print(f"\n{'='*100}")
        print("✓ MODEL TRAINING COMPLETE")
        print(f"{'='*100}")
        return accuracy

def main():
    """Run complete training pipeline"""
    prep = DataPreparation()
    prep.load_data()
    prep.clean_data()
    prep.prepare_features_and_target()
    X_scaled = prep.scale_features()
    y_encoded = prep.encode_target()
    prep.save_preprocessors()
    
    trainer = ModelTraining(X_scaled, y_encoded, prep.X.columns.tolist())
    trainer.run_training_pipeline()

if __name__ == '__main__':
    main()