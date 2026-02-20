"""
Exploratory Data Analysis (EDA)
Visualize and understand the data patterns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_preparation import DataPreparation
import os
from datetime import datetime

class ExploratoryAnalysis:
    def __init__(self, prep):
        self.prep = prep
        self.df = prep.df
        self.X = prep.X
        self.y = prep.y
        self.reports_dir = 'reports'
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (14, 8)
        
        os.makedirs('output', exist_ok=True)
    
    def plot_class_distribution(self):
        """Plot distribution of target classes"""
        print("\n=== PLOTTING CLASS DISTRIBUTION ===")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#667eea', '#f093fb', '#4facfe']
        self.y.value_counts().sort_index().plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=1.5)
        
        ax.set_title('Distribution of A-Level Pathways', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Pathway', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Students', fontsize=12, fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        
        for container in ax.containers:
            ax.bar_label(container, fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('output/01_class_distribution.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: output/01_class_distribution.png")
        plt.close()
    
    def plot_term_performance_by_level(self):
        """Plot average scores by level and term"""
        print("\n=== PLOTTING TERM PERFORMANCE BY LEVEL ===")
        
        for level in ['s1', 's2', 's3']:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            for term_idx, term in enumerate([1, 2]):
                term_cols = [col for col in self.X.columns if f'{level}_term_{term}' in col]
                term_data = self.X[term_cols].copy()
                term_data.columns = [col.replace(f'{level}_term_{term}_', '') for col in term_cols]
                
                data_with_y = term_data.copy()
                data_with_y['pathway'] = self.y.values
                
                avg_scores = data_with_y.groupby('pathway').mean().sort_index()
                
                avg_scores.plot(kind='bar', ax=axes[term_idx], edgecolor='black', linewidth=1.2)
                axes[term_idx].set_title(f'{level.upper()} - Term {term} Performance', fontsize=12, fontweight='bold')
                axes[term_idx].set_xlabel('Pathway', fontsize=10)
                axes[term_idx].set_ylabel('Average Score', fontsize=10)
                axes[term_idx].set_xticklabels(axes[term_idx].get_xticklabels(), rotation=45)
                axes[term_idx].set_ylim([0, 100])
                axes[term_idx].legend(title='Subject', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            
            plt.suptitle(f'Subject Performance by Pathway - {level.upper()}', fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(f'output/02_term_performance_{level}.png', dpi=300, bbox_inches='tight')
            print(f"✓ Saved: output/02_term_performance_{level}.png")
            plt.close()
    
    def plot_boxplots_s3_by_pathway(self):
        """Box plots for S3 scores by pathway"""
        print("\n=== PLOTTING S3 TERM ANALYSIS BY PATHWAY ===")
        
        for term in [1, 2]:
            term_cols = [col for col in self.X.columns if f's3_term_{term}' in col]
            
            if len(term_cols) > 0:
                num_subjects = len(term_cols)
                cols = 3
                rows = (num_subjects + 2) // 3
                
                fig, axes = plt.subplots(rows, cols, figsize=(15, 4*rows))
                axes = axes.flatten()
                
                for idx, col in enumerate(term_cols):
                    subject = col.replace(f's3_term_{term}_', '')
                    
                    data_plot = pd.DataFrame({
                        'Score': self.X[col],
                        'Pathway': self.y
                    })
                    
                    sns.boxplot(data=data_plot, x='Pathway', y='Score', ax=axes[idx], palette='Set2')
                    axes[idx].set_title(f'S3 Term {term} - {subject.title()}', fontsize=11, fontweight='bold')
                    axes[idx].set_ylim([0, 100])
                    axes[idx].grid(axis='y', alpha=0.3)
                
                for idx in range(num_subjects, len(axes)):
                    axes[idx].set_visible(False)
                
                plt.suptitle(f'S3 Term {term} - Score Distribution by Pathway', fontsize=14, fontweight='bold', y=1.00)
                plt.tight_layout()
                plt.savefig(f'output/03_s3_term_{term}_boxplots.png', dpi=300, bbox_inches='tight')
                print(f"✓ Saved: output/03_s3_term_{term}_boxplots.png")
                plt.close()
    
    def plot_progression_across_levels(self):
        """Plot student progression from S1 to S3"""
        print("\n=== PLOTTING PROGRESSION ACROSS LEVELS ===")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        levels = ['s1', 's2', 's3']
        pathways = sorted(self.y.unique())
        
        for pathway in pathways:
            mask = self.y == pathway
            level_avgs = []
            
            for level in levels:
                level_cols = [col for col in self.X.columns if f'{level}_' in col]
                level_avg = self.X.loc[mask, level_cols].mean().mean()
                level_avgs.append(level_avg)
            
            ax.plot(levels, level_avgs, marker='o', linewidth=2.5, markersize=10, label=pathway)
        
        ax.set_title('Student Performance Progression (S1 → S2 → S3)', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Academic Level', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Score', fontsize=12, fontweight='bold')
        ax.set_ylim([50, 100])
        ax.legend(title='Pathway', fontsize=11, title_fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('output/04_progression_across_levels.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: output/04_progression_across_levels.png")
        plt.close()
    
    def plot_feature_correlation(self):
        """Plot correlation between features"""
        print("\n=== PLOTTING FEATURE CORRELATIONS ===")
        
        s3_cols = [col for col in self.X.columns if 's3_' in col]
        s3_data = self.X[s3_cols]
        corr_matrix = s3_data.corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
                   cbar_kws={'label': 'Correlation'}, vmin=-1, vmax=1, center=0)
        ax.set_title('Feature Correlation Matrix (S3 Scores)', fontsize=14, fontweight='bold', pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('output/05_correlation_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: output/05_correlation_matrix.png")
        plt.close()
        
        return corr_matrix
    
    def plot_score_ranges_by_pathway(self):
        """Violin plots showing score distributions"""
        print("\n=== PLOTTING SCORE RANGES BY PATHWAY ===")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (ax, level) in enumerate(zip(axes, ['s1', 's2', 's3'])):
            level_cols = [col for col in self.X.columns if f'{level}_' in col]
            level_avg = self.X[level_cols].mean(axis=1)
            
            data_level = pd.DataFrame({
                'Average Score': level_avg,
                'Pathway': self.y
            })
            
            sns.violinplot(data=data_level, x='Pathway', y='Average Score', ax=ax, palette='Set2')
            ax.set_title(f'{level.upper()} Score Distribution', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 100])
            ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Student Score Distributions by Pathway', fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig('output/06_score_distributions.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: output/06_score_distributions.png")
        plt.close()
    
    def run_eda(self):
        """Run complete EDA pipeline"""
        print(f"\n{'='*100}")
        print("EXPLORATORY DATA ANALYSIS")
        print(f"{'='*100}")
        
        self.plot_class_distribution()
        self.plot_term_performance_by_level()
        self.plot_boxplots_s3_by_pathway()
        self.plot_progression_across_levels()
        self.plot_feature_correlation()
        self.plot_score_ranges_by_pathway()
        
        print(f"\n{'='*100}")
        print("✓ EDA COMPLETE - All visualizations saved to output/ directory")
        print(f"{'='*100}")

def main():
    """Run EDA"""
    prep = DataPreparation()
    prep.load_data()
    prep.clean_data()
    prep.prepare_features_and_target()
    
    eda = ExploratoryAnalysis(prep)
    eda.run_eda()

if __name__ == '__main__':
    main()