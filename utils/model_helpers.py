"""
Model Helper Functions for Customer Churn Prediction Project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple, Any
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import logging
import pickle
import joblib
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Class for training and evaluating machine learning models"""
    
    def __init__(self):
        self.models = {}
        self.training_history = []
        self.evaluation_results = {}
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2,
                    validation_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into train, validation, and test sets"""
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: separate train and validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                   model_type: str = 'random_forest', hyperparameters: Dict = None) -> Any:
        """Train a machine learning model"""
        if hyperparameters is None:
            hyperparameters = {}
        
        # Initialize model based on type
        if model_type == 'random_forest':
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': 42
            }
            model = RandomForestClassifier(**{**default_params, **hyperparameters})
        
        elif model_type == 'xgboost':
            default_params = {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42
            }
            model = xgb.XGBClassifier(**{**default_params, **hyperparameters})
        
        elif model_type == 'logistic_regression':
            default_params = {
                'C': 1.0,
                'penalty': 'l2',
                'random_state': 42,
                'max_iter': 1000
            }
            model = LogisticRegression(**{**default_params, **hyperparameters})
        
        elif model_type == 'gradient_boosting':
            default_params = {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': 42
            }
            model = GradientBoostingClassifier(**{**default_params, **hyperparameters})
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Train model
        start_time = datetime.now()
        model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Store model and training info
        model_name = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.models[model_name] = model
        
        self.training_history.append({
            'model_name': model_name,
            'model_type': model_type,
            'hyperparameters': hyperparameters,
            'training_time': training_time,
            'training_samples': len(X_train),
            'feature_count': X_train.shape[1],
            'timestamp': datetime.now().isoformat()
        })
        
        logger.info(f"Trained {model_type} model in {training_time:.2f} seconds")
        return model
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = None) -> Dict:
        """Evaluate model performance"""
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred)
        }
        
        # Add AUC if probabilities are available
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # ROC curve data
        roc_data = None
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_data = {
                'false_positive_rate': fpr.tolist(),
                'true_positive_rate': tpr.tolist()
            }
        
        # Precision-Recall curve data
        pr_data = None
        if y_pred_proba is not None:
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_data = {
                'precision': precision.tolist(),
                'recall': recall.tolist()
            }
        
        evaluation_result = {
            'model_name': model_name,
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'roc_curve': roc_data,
            'precision_recall_curve': pr_data,
            'test_samples': len(X_test),
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        if model_name:
            self.evaluation_results[model_name] = evaluation_result
        
        return evaluation_result
    
    def cross_validate_model(self, model: Any, X: pd.DataFrame, y: pd.Series,
                           cv_folds: int = 5, scoring: str = 'roc_auc') -> Dict:
        """Perform cross-validation on model"""
        cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring=scoring)
        
        cv_result = {
            'cv_scores': cv_scores.tolist(),
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'scoring_metric': scoring,
            'cv_folds': cv_folds
        }
        
        return cv_result


class HyperparameterTuner:
    """Class for hyperparameter tuning"""
    
    def __init__(self):
        self.tuning_results = {}
        self.best_params = {}
    
    def grid_search(self, X: pd.DataFrame, y: pd.Series, model_type: str = 'random_forest',
                   param_grid: Dict = None, cv_folds: int = 5, scoring: str = 'roc_auc') -> Dict:
        """Perform grid search for hyperparameter tuning"""
        if param_grid is None:
            param_grid = self._get_default_param_grid(model_type)
        
        # Initialize model
        if model_type == 'random_forest':
            model = RandomForestClassifier(random_state=42)
        elif model_type == 'xgboost':
            model = xgb.XGBClassifier(random_state=42)
        elif model_type == 'logistic_regression':
            model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'gradient_boosting':
            model = GradientBoostingClassifier(random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Perform grid search
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
        
        start_time = datetime.now()
        grid_search.fit(X, y)
        tuning_time = (datetime.now() - start_time).total_seconds()
        
        # Store results
        result_key = f"{model_type}_grid_search"
        self.tuning_results[result_key] = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_,
            'tuning_time': tuning_time,
            'param_grid': param_grid,
            'scoring': scoring,
            'cv_folds': cv_folds
        }
        
        self.best_params[model_type] = grid_search.best_params_
        
        logger.info(f"Grid search completed in {tuning_time:.2f} seconds. Best score: {grid_search.best_score_:.4f}")
        
        return self.tuning_results[result_key]
    
    def random_search(self, X: pd.DataFrame, y: pd.Series, model_type: str = 'random_forest',
                     param_distributions: Dict = None, n_iter: int = 100, cv_folds: int = 5,
                     scoring: str = 'roc_auc') -> Dict:
        """Perform random search for hyperparameter tuning"""
        if param_distributions is None:
            param_distributions = self._get_default_param_distributions(model_type)
        
        # Initialize model
        if model_type == 'random_forest':
            model = RandomForestClassifier(random_state=42)
        elif model_type == 'xgboost':
            model = xgb.XGBClassifier(random_state=42)
        elif model_type == 'logistic_regression':
            model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == 'gradient_boosting':
            model = GradientBoostingClassifier(random_state=42)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Perform random search
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=-1,
            verbose=1,
            random_state=42
        )
        
        start_time = datetime.now()
        random_search.fit(X, y)
        tuning_time = (datetime.now() - start_time).total_seconds()
        
        # Store results
        result_key = f"{model_type}_random_search"
        self.tuning_results[result_key] = {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'cv_results': random_search.cv_results_,
            'tuning_time': tuning_time,
            'param_distributions': param_distributions,
            'n_iter': n_iter,
            'scoring': scoring,
            'cv_folds': cv_folds
        }
        
        self.best_params[model_type] = random_search.best_params_
        
        logger.info(f"Random search completed in {tuning_time:.2f} seconds. Best score: {random_search.best_score_:.4f}")
        
        return self.tuning_results[result_key]
    
    def _get_default_param_grid(self, model_type: str) -> Dict:
        """Get default parameter grid for grid search"""
        param_grids = {
            'random_forest': {
                'n_estimators': [100, 200, 500],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'xgboost': {
                'n_estimators': [100, 200, 500],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 6, 9],
                'subsample': [0.8, 0.9, 1.0]
            },
            'logistic_regression': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'gradient_boosting': {
                'n_estimators': [100, 200, 500],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 0.9, 1.0]
            }
        }
        
        return param_grids.get(model_type, {})
    
    def _get_default_param_distributions(self, model_type: str) -> Dict:
        """Get default parameter distributions for random search"""
        param_distributions = {
            'random_forest': {
                'n_estimators': [50, 100, 200, 300, 500, 1000],
                'max_depth': [5, 10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10, 15, 20],
                'min_samples_leaf': [1, 2, 4, 6, 8],
                'max_features': ['sqrt', 'log2', None]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200, 300, 500, 1000],
                'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
                'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0]
            },
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga', 'lbfgs']
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200, 300, 500, 1000],
                'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2, 0.3],
                'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'min_samples_split': [2, 5, 10, 15, 20]
            }
        }
        
        return param_distributions.get(model_type, {})


class ModelPersistence:
    """Class for model persistence and loading"""
    
    @staticmethod
    def save_model(model: Any, filepath: str, metadata: Dict = None) -> None:
        """Save model to file"""
        # Prepare model data
        model_data = {
            'model': model,
            'metadata': metadata or {},
            'save_timestamp': datetime.now().isoformat(),
            'model_type': type(model).__name__
        }
        
        # Save model
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @staticmethod
    def load_model(filepath: str) -> Tuple[Any, Dict]:
        """Load model from file"""
        model_data = joblib.load(filepath)
        model = model_data['model']
        metadata = model_data.get('metadata', {})
        
        logger.info(f"Model loaded from {filepath}")
        return model, metadata
    
    @staticmethod
    def save_model_artifacts(model: Any, model_name: str, artifacts_dir: str,
                           evaluation_results: Dict = None, feature_names: List[str] = None) -> None:
        """Save model and related artifacts"""
        import os
        
        # Create artifacts directory if it doesn't exist
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(artifacts_dir, f"{model_name}.pkl")
        metadata = {
            'model_name': model_name,
            'feature_names': feature_names,
            'evaluation_results': evaluation_results
        }
        ModelPersistence.save_model(model, model_path, metadata)
        
        # Save evaluation results
        if evaluation_results:
            eval_path = os.path.join(artifacts_dir, f"{model_name}_evaluation.json")
            with open(eval_path, 'w') as f:
                json.dump(evaluation_results, f, indent=2, default=str)
        
        # Save feature names
        if feature_names:
            features_path = os.path.join(artifacts_dir, f"{model_name}_features.txt")
            with open(features_path, 'w') as f:
                f.write('\n'.join(feature_names))
        
        logger.info(f"Model artifacts saved to {artifacts_dir}")


class ModelCalibrator:
    """Class for model calibration"""
    
    def __init__(self):
        self.calibrated_models = {}
    
    def calibrate_model(self, model: Any, X_calib: pd.DataFrame, y_calib: pd.Series,
                       method: str = 'isotonic', model_name: str = None) -> Any:
        """Calibrate model probabilities"""
        # Create calibrated classifier
        calibrated_model = CalibratedClassifierCV(
            model, method=method, cv='prefit'
        )
        
        # Fit calibration
        calibrated_model.fit(X_calib, y_calib)
        
        # Store calibrated model
        if model_name:
            self.calibrated_models[model_name] = calibrated_model
        
        logger.info(f"Model calibrated using {method} method")
        return calibrated_model
    
    def evaluate_calibration(self, model: Any, calibrated_model: Any,
                           X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate calibration quality"""
        from sklearn.calibration import calibration_curve
        import matplotlib.pyplot as plt
        
        # Get probabilities
        prob_original = model.predict_proba(X_test)[:, 1]
        prob_calibrated = calibrated_model.predict_proba(X_test)[:, 1]
        
        # Calibration curves
        fraction_of_positives_orig, mean_predicted_value_orig = calibration_curve(
            y_test, prob_original, n_bins=10
        )
        fraction_of_positives_calib, mean_predicted_value_calib = calibration_curve(
            y_test, prob_calibrated, n_bins=10
        )
        
        # Brier scores (lower is better)
        from sklearn.metrics import brier_score_loss
        brier_orig = brier_score_loss(y_test, prob_original)
        brier_calib = brier_score_loss(y_test, prob_calibrated)
        
        calibration_results = {
            'original_brier_score': brier_orig,
            'calibrated_brier_score': brier_calib,
            'brier_improvement': brier_orig - brier_calib,
            'calibration_curve_original': {
                'fraction_of_positives': fraction_of_positives_orig.tolist(),
                'mean_predicted_value': mean_predicted_value_orig.tolist()
            },
            'calibration_curve_calibrated': {
                'fraction_of_positives': fraction_of_positives_calib.tolist(),
                'mean_predicted_value': mean_predicted_value_calib.tolist()
            }
        }
        
        return calibration_results


def create_model_pipeline(model_type: str, hyperparameters: Dict = None,
                         calibration: bool = False) -> Dict:
    """Create complete model pipeline configuration"""
    pipeline_config = {
        'model_type': model_type,
        'hyperparameters': hyperparameters or {},
        'calibration': calibration,
        'evaluation_metrics': [
            'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'
        ],
        'cross_validation': {
            'enabled': True,
            'folds': 5,
            'scoring': 'roc_auc'
        },
        'hyperparameter_tuning': {
            'enabled': False,
            'method': 'grid_search',
            'n_iter': 100
        }
    }
    
    return pipeline_config


def compare_models(evaluation_results: Dict[str, Dict]) -> pd.DataFrame:
    """Compare performance of multiple models"""
    comparison_data = []
    
    for model_name, results in evaluation_results.items():
        metrics = results.get('metrics', {})
        comparison_data.append({
            'model': model_name,
            'accuracy': metrics.get('accuracy', 0),
            'precision': metrics.get('precision', 0),
            'recall': metrics.get('recall', 0),
            'f1_score': metrics.get('f1_score', 0),
            'roc_auc': metrics.get('roc_auc', 0)
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
    
    return comparison_df
