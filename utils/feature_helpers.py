"""
Feature Engineering Helper Functions for Customer Churn Prediction Project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Class for creating and engineering features for churn prediction"""
    
    def __init__(self):
        self.feature_log = []
        self.feature_importance = {}
    
    def create_recency_features(self, df: pd.DataFrame, date_columns: List[str],
                              reference_date: datetime = None) -> pd.DataFrame:
        """Create recency-based features from date columns"""
        if reference_date is None:
            reference_date = datetime.now()
        
        df_features = df.copy()
        
        for col in date_columns:
            if col in df_features.columns:
                # Convert to datetime if not already
                df_features[col] = pd.to_datetime(df_features[col])
                
                # Days since last event
                df_features[f'days_since_{col}'] = (reference_date - df_features[col]).dt.days
                
                # Recency score (inverse of days)
                df_features[f'recency_score_{col}'] = 1 / (1 + df_features[f'days_since_{col}'])
                
                self.feature_log.append({
                    'operation': 'create_recency_features',
                    'column': col,
                    'features_created': [f'days_since_{col}', f'recency_score_{col}']
                })
        
        return df_features
    
    def create_frequency_features(self, df: pd.DataFrame, customer_id_col: str,
                                 event_columns: List[str], time_windows: List[int] = None) -> pd.DataFrame:
        """Create frequency-based features for different time windows"""
        if time_windows is None:
            time_windows = [7, 30, 90, 365]  # days
        
        df_features = df.copy()
        
        for event_col in event_columns:
            if event_col in df_features.columns and 'date' in event_col.lower():
                # Convert to datetime
                df_features[event_col] = pd.to_datetime(df_features[event_col])
                
                for window in time_windows:
                    cutoff_date = datetime.now() - timedelta(days=window)
                    
                    # Count events in time window
                    event_count = df_features[df_features[event_col] >= cutoff_date].groupby(
                        customer_id_col).size()
                    
                    feature_name = f'{event_col}_count_{window}d'
                    df_features[feature_name] = df_features[customer_id_col].map(event_count).fillna(0)
                    
                    # Frequency per day
                    df_features[f'{feature_name}_per_day'] = df_features[feature_name] / window
                
                self.feature_log.append({
                    'operation': 'create_frequency_features',
                    'column': event_col,
                    'time_windows': time_windows
                })
        
        return df_features
    
    def create_monetary_features(self, df: pd.DataFrame, customer_id_col: str,
                               monetary_columns: List[str], time_windows: List[int] = None) -> pd.DataFrame:
        """Create monetary features for different time windows"""
        if time_windows is None:
            time_windows = [7, 30, 90, 365]  # days
        
        df_features = df.copy()
        
        # Ensure date column exists
        date_col = None
        for col in df_features.columns:
            if 'date' in col.lower() and df_features[col].dtype == 'object':
                date_col = col
                break
        
        if date_col:
            df_features[date_col] = pd.to_datetime(df_features[date_col])
        
        for monetary_col in monetary_columns:
            if monetary_col in df_features.columns:
                for window in time_windows:
                    cutoff_date = datetime.now() - timedelta(days=window)
                    
                    if date_col:
                        # Sum in time window
                        monetary_sum = df_features[df_features[date_col] >= cutoff_date].groupby(
                            customer_id_col)[monetary_col].sum()
                        
                        # Average in time window
                        monetary_avg = df_features[df_features[date_col] >= cutoff_date].groupby(
                            customer_id_col)[monetary_col].mean()
                        
                        # Monetary per day
                        monetary_per_day = monetary_sum / window
                    else:
                        # If no date column, use all data
                        monetary_sum = df_features.groupby(customer_id_col)[monetary_col].sum()
                        monetary_avg = df_features.groupby(customer_id_col)[monetary_col].mean()
                        monetary_per_day = monetary_sum / window
                    
                    # Add features
                    feature_base = f'{monetary_col}_{window}d'
                    df_features[f'{feature_base}_sum'] = df_features[customer_id_col].map(monetary_sum).fillna(0)
                    df_features[f'{feature_base}_avg'] = df_features[customer_id_col].map(monetary_avg).fillna(0)
                    df_features[f'{feature_base}_per_day'] = df_features[customer_id_col].map(monetary_per_day).fillna(0)
                
                self.feature_log.append({
                    'operation': 'create_monetary_features',
                    'column': monetary_col,
                    'time_windows': time_windows
                })
        
        return df_features
    
    def create_engagement_features(self, df: pd.DataFrame, customer_id_col: str,
                                 engagement_columns: List[str]) -> pd.DataFrame:
        """Create customer engagement features"""
        df_features = df.copy()
        
        for col in engagement_columns:
            if col in df_features.columns:
                # Engagement ratios
                if df_features[col].sum() > 0:
                    df_features[f'{col}_ratio'] = df_features[col] / df_features[col].sum()
                
                # Engagement percentiles
                df_features[f'{col}_percentile'] = df_features[col].rank(pct=True)
                
                # Engagement score (normalized)
                if df_features[col].max() > df_features[col].min():
                    df_features[f'{col}_score'] = (df_features[col] - df_features[col].min()) / (
                        df_features[col].max() - df_features[col].min())
                
                self.feature_log.append({
                    'operation': 'create_engagement_features',
                    'column': col,
                    'features_created': [f'{col}_ratio', f'{col}_percentile', f'{col}_score']
                })
        
        return df_features
    
    def create_interaction_features(self, df: pd.DataFrame, feature_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """Create interaction features between pairs of variables"""
        df_features = df.copy()
        
        for feat1, feat2 in feature_pairs:
            if feat1 in df_features.columns and feat2 in df_features.columns:
                # Multiplication interaction
                df_features[f'{feat1}_x_{feat2}'] = df_features[feat1] * df_features[feat2]
                
                # Division interaction (avoid division by zero)
                df_features[f'{feat1}_div_{feat2}'] = np.where(
                    df_features[feat2] != 0,
                    df_features[feat1] / df_features[feat2],
                    0
                )
                
                # Difference interaction
                df_features[f'{feat1}_minus_{feat2}'] = df_features[feat1] - df_features[feat2]
                
                self.feature_log.append({
                    'operation': 'create_interaction_features',
                    'features': [feat1, feat2],
                    'interactions_created': [f'{feat1}_x_{feat2}', f'{feat1}_div_{feat2}', f'{feat1}_minus_{feat2}']
                })
        
        return df_features
    
    def create_aggregation_features(self, df: pd.DataFrame, customer_id_col: str,
                                  numeric_columns: List[str]) -> pd.DataFrame:
        """Create aggregation features by customer"""
        df_features = df.copy()
        
        for col in numeric_columns:
            if col in df_features.columns and col != customer_id_col:
                # Customer-level aggregations
                agg_stats = df_features.groupby(customer_id_col)[col].agg([
                    'mean', 'std', 'min', 'max', 'sum', 'count'
                ]).reset_index()
                
                # Rename columns
                agg_stats.columns = [customer_id_col] + [f'{col}_{stat}' for stat in ['mean', 'std', 'min', 'max', 'sum', 'count']]
                
                # Merge back to original dataframe
                df_features = df_features.merge(agg_stats, on=customer_id_col, how='left')
                
                self.feature_log.append({
                    'operation': 'create_aggregation_features',
                    'column': col,
                    'aggregations': ['mean', 'std', 'min', 'max', 'sum', 'count']
                })
        
        return df_features


class FeatureSelector:
    """Class for selecting the most relevant features"""
    
    def __init__(self):
        self.selection_results = {}
        self.selected_features = []
    
    def correlation_analysis(self, df: pd.DataFrame, target_col: str,
                           threshold: float = 0.95) -> Tuple[List[str], pd.DataFrame]:
        """Remove highly correlated features"""
        # Calculate correlation matrix
        corr_matrix = df.drop(columns=[target_col]).corr().abs()
        
        # Find highly correlated pairs
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Identify features to drop
        to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > threshold)]
        
        # Features to keep
        features_to_keep = [col for col in df.columns if col not in to_drop and col != target_col]
        
        self.selection_results['correlation_analysis'] = {
            'features_dropped': to_drop,
            'features_kept': features_to_keep,
            'threshold': threshold
        }
        
        return features_to_keep, corr_matrix
    
    def univariate_selection(self, X: pd.DataFrame, y: pd.Series, method: str = 'f_classif',
                           k: int = 20) -> List[str]:
        """Select features using univariate statistical tests"""
        if method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=k)
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        else:
            raise ValueError(f"Unsupported method: {method}")
        
        # Fit selector
        selector.fit(X, y)
        
        # Get selected features
        selected_features = X.columns[selector.get_support()].tolist()
        
        # Get feature scores
        feature_scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_
        }).sort_values('score', ascending=False)
        
        self.selection_results['univariate_selection'] = {
            'method': method,
            'k': k,
            'selected_features': selected_features,
            'feature_scores': feature_scores
        }
        
        return selected_features
    
    def recursive_feature_elimination(self, X: pd.DataFrame, y: pd.Series,
                                    estimator=None, n_features: int = 20) -> List[str]:
        """Select features using recursive feature elimination"""
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Create RFE selector
        rfe = RFE(estimator=estimator, n_features_to_select=n_features)
        
        # Fit RFE
        rfe.fit(X, y)
        
        # Get selected features
        selected_features = X.columns[rfe.get_support()].tolist()
        
        # Get feature rankings
        feature_rankings = pd.DataFrame({
            'feature': X.columns,
            'ranking': rfe.ranking_
        }).sort_values('ranking')
        
        self.selection_results['recursive_feature_elimination'] = {
            'estimator': type(estimator).__name__,
            'n_features': n_features,
            'selected_features': selected_features,
            'feature_rankings': feature_rankings
        }
        
        return selected_features
    
    def feature_importance_selection(self, X: pd.DataFrame, y: pd.Series,
                                    estimator=None, threshold: float = 0.01) -> List[str]:
        """Select features based on importance scores"""
        if estimator is None:
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Fit estimator
        estimator.fit(X, y)
        
        # Get feature importances
        importances = estimator.feature_importances_
        
        # Create importance dataframe
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Select features above threshold
        selected_features = importance_df[importance_df['importance'] >= threshold]['feature'].tolist()
        
        self.selection_results['feature_importance_selection'] = {
            'estimator': type(estimator).__name__,
            'threshold': threshold,
            'selected_features': selected_features,
            'feature_importances': importance_df
        }
        
        return selected_features
    
    def combine_selection_methods(self, selection_results: Dict[str, List[str]],
                                min_votes: int = 2) -> List[str]:
        """Combine results from multiple selection methods"""
        # Count votes for each feature
        feature_votes = {}
        
        for method, features in selection_results.items():
            for feature in features:
                if feature not in feature_votes:
                    feature_votes[feature] = 0
                feature_votes[feature] += 1
        
        # Select features with minimum votes
        selected_features = [feat for feat, votes in feature_votes.items() if votes >= min_votes]
        
        # Create voting summary
        voting_summary = pd.DataFrame([
            {'feature': feat, 'votes': votes}
            for feat, votes in feature_votes.items()
        ]).sort_values('votes', ascending=False)
        
        self.selection_results['combined_selection'] = {
            'min_votes': min_votes,
            'selected_features': selected_features,
            'voting_summary': voting_summary
        }
        
        self.selected_features = selected_features
        return selected_features


def scale_features(X: pd.DataFrame, method: str = 'standard',
                  features_to_scale: List[str] = None) -> Tuple[pd.DataFrame, object]:
    """Scale numerical features"""
    if features_to_scale is None:
        features_to_scale = X.select_dtypes(include=[np.number]).columns.tolist()
    
    X_scaled = X.copy()
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaling method: {method}")
    
    # Fit and transform selected features
    X_scaled[features_to_scale] = scaler.fit_transform(X[features_to_scale])
    
    logger.info(f"Scaled {len(features_to_scale)} features using {method} scaling")
    return X_scaled, scaler


def create_feature_matrix(df: pd.DataFrame, feature_config: Dict) -> pd.DataFrame:
    """Create feature matrix based on configuration"""
    feature_matrix = df.copy()
    
    # Apply feature engineering based on config
    if 'recency_features' in feature_config:
        engineer = FeatureEngineer()
        feature_matrix = engineer.create_recency_features(
            feature_matrix,
            feature_config['recency_features']['date_columns'],
            feature_config['recency_features'].get('reference_date')
        )
    
    if 'frequency_features' in feature_config:
        engineer = FeatureEngineer()
        feature_matrix = engineer.create_frequency_features(
            feature_matrix,
            feature_config['frequency_features']['customer_id_col'],
            feature_config['frequency_features']['event_columns'],
            feature_config['frequency_features'].get('time_windows')
        )
    
    if 'monetary_features' in feature_config:
        engineer = FeatureEngineer()
        feature_matrix = engineer.create_monetary_features(
            feature_matrix,
            feature_config['monetary_features']['customer_id_col'],
            feature_config['monetary_features']['monetary_columns'],
            feature_config['monetary_features'].get('time_windows')
        )
    
    return feature_matrix


def get_feature_importance_summary(feature_selector: FeatureSelector) -> Dict:
    """Get summary of feature selection results"""
    summary = {
        'selection_methods_used': list(feature_selector.selection_results.keys()),
        'final_selected_features': feature_selector.selected_features,
        'total_features_selected': len(feature_selector.selected_features)
    }
    
    # Add method-specific summaries
    for method, results in feature_selector.selection_results.items():
        if 'selected_features' in results:
            summary[f'{method}_count'] = len(results['selected_features'])
    
    return summary
