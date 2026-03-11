"""
Data Helper Functions for Customer Churn Prediction Project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import logging
from datetime import datetime, timedelta
import re

logger = logging.getLogger(__name__)


class DataValidator:
    """Class for validating data quality and integrity"""
    
    def __init__(self, validation_rules: Dict = None):
        self.validation_rules = validation_rules or {}
        self.validation_results = {}
    
    def validate_not_null(self, df: pd.DataFrame, columns: List[str]) -> Dict:
        """Check for null values in specified columns"""
        results = {}
        for col in columns:
            if col in df.columns:
                null_count = df[col].isnull().sum()
                null_percentage = (null_count / len(df)) * 100
                results[col] = {
                    'null_count': null_count,
                    'null_percentage': null_percentage,
                    'passed': null_count == 0
                }
            else:
                results[col] = {
                    'error': f'Column {col} not found in dataframe',
                    'passed': False
                }
        return results
    
    def validate_unique(self, df: pd.DataFrame, columns: List[str]) -> Dict:
        """Check for uniqueness in specified columns"""
        results = {}
        for col in columns:
            if col in df.columns:
                unique_count = df[col].nunique()
                total_count = len(df)
                uniqueness_percentage = (unique_count / total_count) * 100
                results[col] = {
                    'unique_count': unique_count,
                    'total_count': total_count,
                    'uniqueness_percentage': uniqueness_percentage,
                    'passed': unique_count == total_count
                }
            else:
                results[col] = {
                    'error': f'Column {col} not found in dataframe',
                    'passed': False
                }
        return results
    
    def validate_range(self, df: pd.DataFrame, column_ranges: Dict) -> Dict:
        """Validate that numeric columns are within specified ranges"""
        results = {}
        for col, range_vals in column_ranges.items():
            if col in df.columns:
                min_val, max_val = range_vals
                col_min = df[col].min()
                col_max = df[col].max()
                
                out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
                results[col] = {
                    'column_min': col_min,
                    'column_max': col_max,
                    'expected_range': range_vals,
                    'out_of_range_count': out_of_range,
                    'passed': out_of_range == 0
                }
            else:
                results[col] = {
                    'error': f'Column {col} not found in dataframe',
                    'passed': False
                }
        return results
    
    def validate_regex(self, df: pd.DataFrame, regex_patterns: Dict) -> Dict:
        """Validate string columns against regex patterns"""
        results = {}
        for col, pattern in regex_patterns.items():
            if col in df.columns:
                try:
                    regex = re.compile(pattern)
                    invalid_count = df[col].astype(str).apply(
                        lambda x: not bool(regex.match(str(x)))
                    ).sum()
                    
                    results[col] = {
                        'pattern': pattern,
                        'invalid_count': invalid_count,
                        'valid_percentage': ((len(df) - invalid_count) / len(df)) * 100,
                        'passed': invalid_count == 0
                    }
                except re.error as e:
                    results[col] = {
                        'error': f'Invalid regex pattern: {e}',
                        'passed': False
                    }
            else:
                results[col] = {
                    'error': f'Column {col} not found in dataframe',
                    'passed': False
                }
        return results


class DataCleaner:
    """Class for cleaning and preprocessing data"""
    
    def __init__(self):
        self.cleaning_log = []
    
    def remove_duplicates(self, df: pd.DataFrame, subset: List[str] = None) -> pd.DataFrame:
        """Remove duplicate rows from dataframe"""
        initial_count = len(df)
        df_cleaned = df.drop_duplicates(subset=subset)
        duplicates_removed = initial_count - len(df_cleaned)
        
        self.cleaning_log.append({
            'operation': 'remove_duplicates',
            'initial_count': initial_count,
            'final_count': len(df_cleaned),
            'duplicates_removed': duplicates_removed
        })
        
        logger.info(f"Removed {duplicates_removed} duplicate rows")
        return df_cleaned
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: Dict = None) -> pd.DataFrame:
        """Handle missing values based on specified strategies"""
        if strategy is None:
            strategy = {
                'numerical': 'median',
                'categorical': 'mode',
                'drop_threshold': 0.5  # Drop columns with >50% missing
            }
        
        df_cleaned = df.copy()
        
        # Drop columns with high missing percentage
        missing_percentages = df_cleaned.isnull().sum() / len(df_cleaned)
        cols_to_drop = missing_percentages[missing_percentages > strategy['drop_threshold']].index.tolist()
        
        if cols_to_drop:
            df_cleaned = df_cleaned.drop(columns=cols_to_drop)
            self.cleaning_log.append({
                'operation': 'drop_high_missing_columns',
                'columns_dropped': cols_to_drop,
                'reason': f'Missing > {strategy["drop_threshold"]*100}%'
            })
        
        # Handle numerical columns
        numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_cleaned[col].isnull().any():
                if strategy['numerical'] == 'median':
                    fill_value = df_cleaned[col].median()
                elif strategy['numerical'] == 'mean':
                    fill_value = df_cleaned[col].mean()
                else:
                    fill_value = 0
                
                df_cleaned[col] = df_cleaned[col].fillna(fill_value)
                self.cleaning_log.append({
                    'operation': 'fill_numerical_missing',
                    'column': col,
                    'strategy': strategy['numerical'],
                    'fill_value': fill_value
                })
        
        # Handle categorical columns
        categorical_cols = df_cleaned.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df_cleaned[col].isnull().any():
                if strategy['categorical'] == 'mode':
                    fill_value = df_cleaned[col].mode().iloc[0] if not df_cleaned[col].mode().empty else 'Unknown'
                else:
                    fill_value = 'Unknown'
                
                df_cleaned[col] = df_cleaned[col].fillna(fill_value)
                self.cleaning_log.append({
                    'operation': 'fill_categorical_missing',
                    'column': col,
                    'strategy': strategy['categorical'],
                    'fill_value': fill_value
                })
        
        return df_cleaned
    
    def detect_outliers(self, df: pd.DataFrame, columns: List[str], method: str = 'iqr', 
                        threshold: float = 1.5) -> Dict:
        """Detect outliers in specified columns"""
        outlier_info = {}
        
        for col in columns:
            if col not in df.columns:
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = df[z_scores > threshold]
            
            outlier_info[col] = {
                'method': method,
                'threshold': threshold,
                'outlier_count': len(outliers),
                'outlier_percentage': (len(outliers) / len(df)) * 100,
                'bounds': {'lower': lower_bound, 'upper': upper_bound} if method == 'iqr' else None
            }
        
        return outlier_info
    
    def remove_outliers(self, df: pd.DataFrame, columns: List[str], method: str = 'iqr',
                       threshold: float = 1.5) -> Tuple[pd.DataFrame, Dict]:
        """Remove outliers from specified columns"""
        df_cleaned = df.copy()
        outlier_info = {}
        
        for col in columns:
            if col not in df_cleaned.columns:
                continue
                
            initial_count = len(df_cleaned)
            
            if method == 'iqr':
                Q1 = df_cleaned[col].quantile(0.25)
                Q3 = df_cleaned[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                mask = (df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)
                df_cleaned = df_cleaned[mask]
                
            elif method == 'zscore':
                z_scores = np.abs((df_cleaned[col] - df_cleaned[col].mean()) / df_cleaned[col].std())
                df_cleaned = df_cleaned[z_scores <= threshold]
            
            final_count = len(df_cleaned)
            outliers_removed = initial_count - final_count
            
            outlier_info[col] = {
                'method': method,
                'threshold': threshold,
                'outliers_removed': outliers_removed,
                'initial_count': initial_count,
                'final_count': final_count
            }
            
            self.cleaning_log.append({
                'operation': 'remove_outliers',
                'column': col,
                'outliers_removed': outliers_removed
            })
        
        return df_cleaned, outlier_info


class DataTransformer:
    """Class for data transformation operations"""
    
    def __init__(self):
        self.transformation_log = []
    
    def create_time_features(self, df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
        """Create time-based features from date columns"""
        df_transformed = df.copy()
        
        for col in date_columns:
            if col in df_transformed.columns:
                # Convert to datetime if not already
                df_transformed[col] = pd.to_datetime(df_transformed[col])
                
                # Extract time features
                df_transformed[f'{col}_year'] = df_transformed[col].dt.year
                df_transformed[f'{col}_month'] = df_transformed[col].dt.month
                df_transformed[f'{col}_day'] = df_transformed[col].dt.day
                df_transformed[f'{col}_dayofweek'] = df_transformed[col].dt.dayofweek
                df_transformed[f'{col}_quarter'] = df_transformed[col].dt.quarter
                
                self.transformation_log.append({
                    'operation': 'create_time_features',
                    'column': col,
                    'features_created': [f'{col}_year', f'{col}_month', f'{col}_day', 
                                        f'{col}_dayofweek', f'{col}_quarter']
                })
        
        return df_transformed
    
    def create_recency_features(self, df: pd.DataFrame, reference_date: datetime = None) -> pd.DataFrame:
        """Create recency features based on reference date"""
        if reference_date is None:
            reference_date = datetime.now()
        
        df_transformed = df.copy()
        
        # Example: days since last interaction, purchase, etc.
        date_cols = [col for col in df_transformed.columns if 'date' in col.lower()]
        
        for col in date_cols:
            if df_transformed[col].dtype == 'object':
                df_transformed[col] = pd.to_datetime(df_transformed[col])
            
            df_transformed[f'days_since_{col}'] = (reference_date - df_transformed[col]).dt.days
            
        return df_transformed
    
    def encode_categorical_features(self, df: pd.DataFrame, encoding_method: str = 'one_hot',
                                 columns: List[str] = None) -> pd.DataFrame:
        """Encode categorical features"""
        df_transformed = df.copy()
        
        if columns is None:
            columns = df_transformed.select_dtypes(include=['object', 'category']).columns.tolist()
        
        for col in columns:
            if col in df_transformed.columns:
                if encoding_method == 'one_hot':
                    dummies = pd.get_dummies(df_transformed[col], prefix=col)
                    df_transformed = pd.concat([df_transformed, dummies], axis=1)
                    df_transformed = df_transformed.drop(columns=[col])
                    
                elif encoding_method == 'label':
                    df_transformed[col] = df_transformed[col].astype('category').cat.codes
                
                self.transformation_log.append({
                    'operation': 'encode_categorical',
                    'column': col,
                    'method': encoding_method
                })
        
        return df_transformed


def load_data(file_path: str, file_type: str = 'csv', **kwargs) -> pd.DataFrame:
    """Load data from various file formats"""
    try:
        if file_type.lower() == 'csv':
            df = pd.read_csv(file_path, **kwargs)
        elif file_type.lower() == 'excel':
            df = pd.read_excel(file_path, **kwargs)
        elif file_type.lower() == 'parquet':
            df = pd.read_parquet(file_path, **kwargs)
        elif file_type.lower() == 'json':
            df = pd.read_json(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        logger.info(f"Successfully loaded data from {file_path}")
        return df
    
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {str(e)}")
        raise


def save_data(df: pd.DataFrame, file_path: str, file_type: str = 'csv', **kwargs) -> None:
    """Save dataframe to various file formats"""
    try:
        if file_type.lower() == 'csv':
            df.to_csv(file_path, index=False, **kwargs)
        elif file_type.lower() == 'excel':
            df.to_excel(file_path, index=False, **kwargs)
        elif file_type.lower() == 'parquet':
            df.to_parquet(file_path, **kwargs)
        elif file_type.lower() == 'json':
            df.to_json(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        logger.info(f"Successfully saved data to {file_path}")
    
    except Exception as e:
        logger.error(f"Error saving data to {file_path}: {str(e)}")
        raise


def get_data_summary(df: pd.DataFrame) -> Dict:
    """Get comprehensive summary of the dataset"""
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentages': (df.isnull().sum() / len(df) * 100).to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'numeric_summary': df.describe().to_dict()
    }
    
    # Add categorical summary
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        summary['categorical_summary'] = {}
        for col in categorical_cols:
            summary['categorical_summary'][col] = {
                'unique_count': df[col].nunique(),
                'top_values': df[col].value_counts().head(10).to_dict()
            }
    
    return summary
