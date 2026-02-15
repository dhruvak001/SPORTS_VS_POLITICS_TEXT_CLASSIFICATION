"""
Machine Learning Models Module
Wrapper classes for various ML algorithms
"""

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from typing import Dict, Any, Tuple
import joblib
import time


class MLModel:
    """
    Base wrapper class for ML models
    """
    
    def __init__(self, model_type: str, **kwargs):
        """
        Initialize model
        
        Args:
            model_type: Type of model ('naive_bayes', 'svm', 'logistic', 'random_forest', 'xgboost')
            **kwargs: Model-specific parameters
        """
        self.model_type = model_type
        self.model = None
        self.best_params = None
        self.training_time = None
        self.prediction_time = None
        
        self._initialize_model(**kwargs)
    
    def _initialize_model(self, **kwargs):
        """Initialize the model based on type"""
        if self.model_type == 'naive_bayes':
            alpha = kwargs.get('alpha', 1.0)
            self.model = MultinomialNB(alpha=alpha)
            
        elif self.model_type == 'svm_linear':
            C = kwargs.get('C', 1.0)
            self.model = LinearSVC(C=C, max_iter=5000, random_state=42)
            
        elif self.model_type == 'svm_rbf':
            C = kwargs.get('C', 1.0)
            gamma = kwargs.get('gamma', 'scale')
            self.model = SVC(C=C, gamma=gamma, kernel='rbf', random_state=42, probability=True)
            
        elif self.model_type == 'logistic':
            C = kwargs.get('C', 1.0)
            penalty = kwargs.get('penalty', 'l2')
            solver = kwargs.get('solver', 'lbfgs')
            max_iter = kwargs.get('max_iter', 1000)
            self.model = LogisticRegression(C=C, penalty=penalty, solver=solver, 
                                           max_iter=max_iter, random_state=42)
            
        elif self.model_type == 'random_forest':
            n_estimators = kwargs.get('n_estimators', 100)
            max_depth = kwargs.get('max_depth', None)
            min_samples_split = kwargs.get('min_samples_split', 2)
            self.model = RandomForestClassifier(n_estimators=n_estimators,
                                               max_depth=max_depth,
                                               min_samples_split=min_samples_split,
                                               random_state=42,
                                               n_jobs=-1)
            
        elif self.model_type == 'gradient_boosting':
            n_estimators = kwargs.get('n_estimators', 100)
            learning_rate = kwargs.get('learning_rate', 0.1)
            max_depth = kwargs.get('max_depth', 3)
            self.model = GradientBoostingClassifier(n_estimators=n_estimators,
                                                   learning_rate=learning_rate,
                                                   max_depth=max_depth,
                                                   random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X, y):
        """
        Train the model
        
        Args:
            X: Training features
            y: Training labels
        """
        start_time = time.time()
        self.model.fit(X, y)
        self.training_time = time.time() - start_time
        return self
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Test features
            
        Returns:
            Predictions
        """
        start_time = time.time()
        predictions = self.model.predict(X)
        self.prediction_time = time.time() - start_time
        return predictions
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Args:
            X: Test features
            
        Returns:
            Class probabilities
        """
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        elif hasattr(self.model, 'decision_function'):
            # For LinearSVC, convert decision function to probabilities
            decision = self.model.decision_function(X)
            # Simple sigmoid transformation
            proba = 1 / (1 + np.exp(-decision))
            return np.vstack([1 - proba, proba]).T
        else:
            raise AttributeError("Model does not support probability predictions")
    
    def cross_validate(self, X, y, cv: int = 5, scoring: str = 'f1') -> Dict[str, float]:
        """
        Perform cross-validation
        
        Args:
            X: Features
            y: Labels
            cv: Number of folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with mean and std scores
        """
        scores = cross_val_score(self.model, X, y, cv=cv, scoring=scoring)
        return {
            'mean': scores.mean(),
            'std': scores.std(),
            'scores': scores
        }
    
    def grid_search(self, X, y, param_grid: Dict, cv: int = 5, 
                   scoring: str = 'f1') -> 'MLModel':
        """
        Perform grid search for hyperparameter tuning
        
        Args:
            X: Training features
            y: Training labels
            param_grid: Parameter grid
            cv: Number of folds
            scoring: Scoring metric
            
        Returns:
            Self with best parameters
        """
        print(f"Starting grid search for {self.model_type}...")
        start_time = time.time()
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.training_time = time.time() - start_time
        
        print(f"Best parameters: {self.best_params}")
        print(f"Best score: {grid_search.best_score_:.4f}")
        
        return self
    
    def save(self, filepath: str):
        """Save model to disk"""
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk"""
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return self


class ModelComparison:
    """
    Compare multiple models on the same dataset
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def add_model(self, name: str, model: MLModel):
        """Add a model to the comparison"""
        self.models[name] = model
    
    def train_all(self, X_train, y_train, X_val=None, y_val=None):
        """Train all models"""
        from .evaluator import ModelEvaluator
        
        evaluator = ModelEvaluator()
        
        for name, model in self.models.items():
            print(f"\n{'='*80}")
            print(f"Training {name}...")
            print(f"{'='*80}")
            
            # Train
            model.fit(X_train, y_train)
            
            # Evaluate on validation set if provided
            if X_val is not None and y_val is not None:
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model.model, 'predict_proba') else None
                
                metrics = evaluator.evaluate(y_val, y_pred, y_pred_proba)
                metrics['training_time'] = model.training_time
                metrics['prediction_time'] = model.prediction_time
                
                self.results[name] = metrics
                
                print(f"\nValidation Results for {name}:")
                for metric, value in metrics.items():
                    if metric not in ['confusion_matrix', 'classification_report']:
                        print(f"  {metric}: {value:.4f}")
        
        return self.results
    
    def get_best_model(self, metric: str = 'f1') -> Tuple[str, MLModel]:
        """
        Get the best performing model
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Tuple of (model_name, model)
        """
        if not self.results:
            raise ValueError("No results available. Train models first.")
        
        best_name = max(self.results.keys(), key=lambda k: self.results[k][metric])
        return best_name, self.models[best_name]


def create_standard_models() -> Dict[str, MLModel]:
    """
    Create a set of standard models for comparison
    
    Returns:
        Dictionary of model name to MLModel
    """
    models = {}
    
    # Naive Bayes
    models['Naive Bayes'] = MLModel('naive_bayes', alpha=1.0)
    
    # Linear SVM
    models['SVM (Linear)'] = MLModel('svm_linear', C=1.0)
    
    # RBF SVM
    models['SVM (RBF)'] = MLModel('svm_rbf', C=1.0, gamma='scale')
    
    # Logistic Regression
    models['Logistic Regression'] = MLModel('logistic', C=1.0)
    
    # Random Forest
    models['Random Forest'] = MLModel('random_forest', n_estimators=100, max_depth=20)
    
    # Gradient Boosting
    models['Gradient Boosting'] = MLModel('gradient_boosting', n_estimators=100)
    
    return models


def get_param_grids() -> Dict[str, Dict]:
    """
    Get parameter grids for hyperparameter tuning
    
    Returns:
        Dictionary mapping model type to parameter grid
    """
    param_grids = {
        'naive_bayes': {
            'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]
        },
        'svm_linear': {
            'C': [0.01, 0.1, 1.0, 10.0, 100.0]
        },
        'svm_rbf': {
            'C': [0.1, 1.0, 10.0],
            'gamma': ['scale', 'auto', 0.001, 0.01]
        },
        'logistic': {
            'C': [0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear']
        },
        'random_forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10]
        },
        'gradient_boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
    }
    
    return param_grids


if __name__ == "__main__":
    # Test models
    from sklearn.datasets import make_classification
    
    print("Testing ML Models\n")
    
    # Create sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    
    # Test single model
    print("Testing Naive Bayes:")
    nb_model = MLModel('naive_bayes')
    nb_model.fit(X[:800], y[:800])
    predictions = nb_model.predict(X[800:])
    print(f"Predictions shape: {predictions.shape}")
    
    print("\n" + "="*80 + "\n")
    
    # Test model comparison
    print("Testing Model Comparison:")
    comparison = ModelComparison()
    
    models = create_standard_models()
    for name, model in list(models.items())[:3]:  # Test first 3 models
        comparison.add_model(name, model)
    
    print("Models added to comparison")
