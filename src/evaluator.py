"""
Model Evaluation Module
Comprehensive evaluation metrics and analysis
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """
    Comprehensive model evaluation
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize evaluator
        
        Args:
            class_names: Names of classes for better reporting
        """
        self.class_names = class_names or ['Class 0', 'Class 1']
    
    def evaluate(self, y_true, y_pred, y_pred_proba=None) -> Dict:
        """
        Compute all evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # Classification report
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=self.class_names, zero_division=0
        )
        
        # ROC-AUC (if probabilities available)
        if y_pred_proba is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def print_metrics(self, metrics: Dict, model_name: str = "Model"):
        """
        Print metrics in a formatted way
        
        Args:
            metrics: Dictionary of metrics
            model_name: Name of the model
        """
        print(f"\n{'='*80}")
        print(f"{model_name} Evaluation Results")
        print(f"{'='*80}")
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        
        if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        
        print(f"\nClassification Report:")
        print(metrics['classification_report'])
    
    def compare_models(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Create comparison table of multiple models
        
        Args:
            results: Dictionary mapping model name to metrics dict
            
        Returns:
            DataFrame with comparison
        """
        comparison_data = []
        
        for model_name, metrics in results.items():
            row = {
                'Model': model_name,
                'Accuracy': metrics.get('accuracy', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1', 0),
            }
            
            if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
                row['ROC-AUC'] = metrics['roc_auc']
            
            if 'training_time' in metrics:
                row['Training Time (s)'] = metrics['training_time']
            
            if 'prediction_time' in metrics:
                row['Prediction Time (s)'] = metrics['prediction_time']
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Sort by F1-score
        if 'F1-Score' in df.columns:
            df = df.sort_values('F1-Score', ascending=False)
        
        return df
    
    def plot_confusion_matrix(self, cm, title: str = "Confusion Matrix", 
                             save_path: Optional[str] = None):
        """
        Plot confusion matrix heatmap
        
        Args:
            cm: Confusion matrix
            title: Plot title
            save_path: Path to save figure
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_name: str = "Model",
                      save_path: Optional[str] = None):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Model name for legend
            save_path: Path to save figure
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, 
                                    model_name: str = "Model",
                                    save_path: Optional[str] = None):
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            model_name: Model name for legend
            save_path: Path to save figure
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, 
                label=f'{model_name} (AP = {avg_precision:.3f})')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Precision-Recall curve saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame,
                             metric: str = 'F1-Score',
                             save_path: Optional[str] = None):
        """
        Plot bar chart comparing models
        
        Args:
            comparison_df: DataFrame from compare_models
            metric: Metric to plot
            save_path: Path to save figure
        """
        plt.figure(figsize=(10, 6))
        
        models = comparison_df['Model'].values
        values = comparison_df[metric].values
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(models)))
        bars = plt.bar(range(len(models)), values, color=colors, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, values)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xlabel('Models', fontsize=12, fontweight='bold')
        plt.ylabel(metric, fontsize=12, fontweight='bold')
        plt.title(f'Model Comparison - {metric}', fontsize=14, fontweight='bold')
        plt.xticks(range(len(models)), models, rotation=45, ha='right')
        plt.ylim([0, max(values) * 1.15])
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_heatmap(self, comparison_df: pd.DataFrame,
                            save_path: Optional[str] = None):
        """
        Plot heatmap of all metrics across models
        
        Args:
            comparison_df: DataFrame from compare_models
            save_path: Path to save figure
        """
        # Select only metric columns
        metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        if 'ROC-AUC' in comparison_df.columns:
            metric_cols.append('ROC-AUC')
        
        data = comparison_df[['Model'] + metric_cols].set_index('Model')
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(data.T, annot=True, fmt='.3f', cmap='YlGnBu', 
                   cbar_kws={'label': 'Score'}, vmin=0, vmax=1)
        plt.title('Model Performance Heatmap', fontsize=14, fontweight='bold')
        plt.ylabel('Metrics', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap saved to {save_path}")
        
        plt.show()


def analyze_errors(y_true, y_pred, texts, n_examples: int = 10) -> pd.DataFrame:
    """
    Analyze misclassified examples
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        texts: Original texts
        n_examples: Number of examples to return
        
    Returns:
        DataFrame with misclassified examples
    """
    errors = []
    
    for i, (true, pred) in enumerate(zip(y_true, y_pred)):
        if true != pred:
            errors.append({
                'index': i,
                'text': texts[i][:200] + '...' if len(texts[i]) > 200 else texts[i],
                'true_label': true,
                'predicted_label': pred,
                'text_length': len(texts[i])
            })
    
    error_df = pd.DataFrame(errors)
    
    if len(error_df) > 0:
        print(f"\nTotal misclassifications: {len(error_df)}")
        print(f"Error rate: {len(error_df) / len(y_true) * 100:.2f}%")
        
        return error_df.head(n_examples)
    else:
        print("No errors found!")
        return pd.DataFrame()


if __name__ == "__main__":
    # Test evaluator
    print("Testing Model Evaluator\n")
    
    # Sample data
    y_true = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 1, 1, 1, 1, 0, 0, 0])
    y_pred_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.6, 0.7, 0.85, 0.15, 0.4, 0.3])
    
    evaluator = ModelEvaluator(class_names=['Sports', 'Politics'])
    
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)
    evaluator.print_metrics(metrics, "Test Model")
