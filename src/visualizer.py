"""
Visualization Module
Create comprehensive visualizations for data analysis and results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from wordcloud import WordCloud
from typing import List, Dict, Optional
from pathlib import Path


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class Visualizer:
    """
    Create various visualizations for the project
    """
    
    def __init__(self, save_dir: str = "results/figures"):
        """
        Initialize visualizer
        
        Args:
            save_dir: Directory to save figures
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_class_distribution(self, labels: pd.Series, title: str = "Class Distribution",
                               save_name: Optional[str] = None):
        """
        Plot class distribution pie chart and bar chart
        
        Args:
            labels: Series of labels
            title: Plot title
            save_name: Filename to save
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Pie chart
        label_counts = labels.value_counts()
        colors = ['#ff9999', '#66b3ff']
        ax1.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%',
               startangle=90, colors=colors, textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax1.set_title(title + ' (Pie Chart)', fontsize=14, fontweight='bold')
        
        # Bar chart
        label_counts.plot(kind='bar', ax=ax2, color=colors, edgecolor='black')
        ax2.set_title(title + ' (Bar Chart)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Class', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.tick_params(axis='x', rotation=0)
        
        # Add value labels on bars
        for i, v in enumerate(label_counts):
            ax2.text(i, v + 10, str(v), ha='center', va='bottom', 
                    fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class distribution saved to {save_path}")
        
        plt.show()
    
    def plot_text_length_distribution(self, texts: pd.Series, labels: pd.Series,
                                      title: str = "Text Length Distribution",
                                      save_name: Optional[str] = None):
        """
        Plot distribution of text lengths by class
        
        Args:
            texts: Series of texts
            labels: Series of labels
            title: Plot title
            save_name: Filename to save
        """
        # Calculate text lengths
        text_lengths = texts.str.len()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Overall distribution
        axes[0, 0].hist(text_lengths, bins=50, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Overall Text Length Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Text Length (characters)', fontsize=10)
        axes[0, 0].set_ylabel('Frequency', fontsize=10)
        axes[0, 0].axvline(text_lengths.mean(), color='red', linestyle='--', 
                          label=f'Mean: {text_lengths.mean():.0f}')
        axes[0, 0].legend()
        
        # Distribution by class
        for i, label in enumerate(labels.unique()):
            class_lengths = text_lengths[labels == label]
            axes[0, 1].hist(class_lengths, bins=30, alpha=0.6, label=label, edgecolor='black')
        
        axes[0, 1].set_title('Text Length by Class', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Text Length (characters)', fontsize=10)
        axes[0, 1].set_ylabel('Frequency', fontsize=10)
        axes[0, 1].legend()
        
        # Box plot
        df_temp = pd.DataFrame({'length': text_lengths, 'label': labels})
        df_temp.boxplot(column='length', by='label', ax=axes[1, 0])
        axes[1, 0].set_title('Text Length Box Plot by Class', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Class', fontsize=10)
        axes[1, 0].set_ylabel('Text Length (characters)', fontsize=10)
        plt.sca(axes[1, 0])
        plt.xticks(rotation=0)
        
        # Statistics table
        stats_data = []
        for label in labels.unique():
            class_lengths = text_lengths[labels == label]
            stats_data.append({
                'Class': label,
                'Mean': class_lengths.mean(),
                'Median': class_lengths.median(),
                'Std': class_lengths.std(),
                'Min': class_lengths.min(),
                'Max': class_lengths.max()
            })
        
        stats_df = pd.DataFrame(stats_data)
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        table = axes[1, 1].table(cellText=stats_df.round(1).values,
                                colLabels=stats_df.columns,
                                cellLoc='center',
                                loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        axes[1, 1].set_title('Statistics Summary', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Text length distribution saved to {save_path}")
        
        plt.show()
    
    def plot_word_cloud(self, texts: List[str], title: str = "Word Cloud",
                       max_words: int = 100, save_name: Optional[str] = None):
        """
        Generate and plot word cloud
        
        Args:
            texts: List of texts
            title: Plot title
            max_words: Maximum words in cloud
            save_name: Filename to save
        """
        # Combine all texts
        combined_text = ' '.join(texts)
        
        # Generate word cloud
        wordcloud = WordCloud(width=800, height=400, 
                             background_color='white',
                             max_words=max_words,
                             colormap='viridis',
                             relative_scaling=0.5,
                             min_font_size=10).generate(combined_text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout(pad=0)
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Word cloud saved to {save_path}")
        
        plt.show()
    
    def plot_top_ngrams(self, ngram_freq: Dict[str, int], n: int = 20,
                       title: str = "Top N-grams", save_name: Optional[str] = None):
        """
        Plot top n-grams as horizontal bar chart
        
        Args:
            ngram_freq: Dictionary of n-gram to frequency
            n: Number of top n-grams to show
            title: Plot title
            save_name: Filename to save
        """
        # Get top n
        top_ngrams = sorted(ngram_freq.items(), key=lambda x: x[1], reverse=True)[:n]
        ngrams, freqs = zip(*top_ngrams)
        
        plt.figure(figsize=(10, 8))
        y_pos = np.arange(len(ngrams))
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(ngrams)))
        plt.barh(y_pos, freqs, color=colors, edgecolor='black')
        plt.yticks(y_pos, ngrams, fontsize=10)
        plt.xlabel('Frequency', fontsize=12, fontweight='bold')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, v in enumerate(freqs):
            plt.text(v + max(freqs)*0.01, i, str(v), va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Top n-grams plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, feature_names: List[str], 
                               importances: np.ndarray, n: int = 20,
                               title: str = "Feature Importance",
                               save_name: Optional[str] = None):
        """
        Plot feature importance
        
        Args:
            feature_names: List of feature names
            importances: Array of importance scores
            n: Number of top features to show
            title: Plot title
            save_name: Filename to save
        """
        # Get top n features
        indices = np.argsort(importances)[::-1][:n]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        plt.figure(figsize=(10, 8))
        y_pos = np.arange(len(top_features))
        
        colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(y_pos, top_importances, color=colors, edgecolor='black')
        plt.yticks(y_pos, top_features, fontsize=10)
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")
        
        plt.show()
    
    def plot_learning_curve(self, train_sizes, train_scores, val_scores,
                           title: str = "Learning Curve",
                           save_name: Optional[str] = None):
        """
        Plot learning curve
        
        Args:
            train_sizes: Array of training set sizes
            train_scores: Training scores for each size
            val_scores: Validation scores for each size
            title: Plot title
            save_name: Filename to save
        """
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training score', linewidth=2)
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.2, color='r')
        
        plt.plot(train_sizes, val_mean, 'o-', color='g', label='Validation score', linewidth=2)
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.2, color='g')
        
        plt.xlabel('Training Set Size', fontsize=12, fontweight='bold')
        plt.ylabel('Score', fontsize=12, fontweight='bold')
        plt.title(title, fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Learning curve saved to {save_path}")
        
        plt.show()
    
    def create_comparison_subplots(self, comparison_df: pd.DataFrame,
                                  save_name: Optional[str] = None):
        """
        Create comprehensive comparison visualization
        
        Args:
            comparison_df: DataFrame with model comparison results
            save_name: Filename to save
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors_list = [plt.cm.Blues, plt.cm.Greens, plt.cm.Oranges, plt.cm.Reds]
        
        for idx, (metric, cmap) in enumerate(zip(metrics, colors_list)):
            ax = axes[idx // 2, idx % 2]
            
            if metric in comparison_df.columns:
                models = comparison_df['Model'].values
                values = comparison_df[metric].values
                
                colors = cmap(np.linspace(0.4, 0.8, len(models)))
                bars = ax.bar(range(len(models)), values, color=colors, edgecolor='black')
                
                # Add value labels
                for bar, val in zip(bars, values):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{val:.3f}', ha='center', va='bottom', 
                           fontsize=9, fontweight='bold')
                
                ax.set_xlabel('Models', fontsize=11, fontweight='bold')
                ax.set_ylabel(metric, fontsize=11, fontweight='bold')
                ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
                ax.set_xticks(range(len(models)))
                ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
                ax.set_ylim([0, max(values) * 1.15])
                ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_name:
            save_path = self.save_dir / save_name
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison subplots saved to {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Test visualizer
    print("Testing Visualizer\n")
    
    # Sample data
    labels = pd.Series(['sports'] * 100 + ['politics'] * 120)
    texts = pd.Series(['sample text'] * 220)
    
    viz = Visualizer()
    print("Visualizer initialized")
