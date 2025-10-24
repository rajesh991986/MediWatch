import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import mlflow
import mlflow.sklearn
from typing import Dict, List, Tuple, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self, target_column: str = 'readmitted'):
        self.target_column = target_column
        self.preprocessor = None
        self.label_encoders = {}
        self.feature_columns = None
        self.numerical_columns = None
        self.categorical_columns = None
        self.high_cardinality_threshold = 10
        self.target_encoder = None
    
    def identify_feature_types(self, df: pd.DataFrame) -> None:
        """Identify numerical and categorical features."""
        self.numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target column from features if present
        if self.target_column in self.numerical_columns:
            self.numerical_columns.remove(self.target_column)
        if self.target_column in self.categorical_columns:
            self.categorical_columns.remove(self.target_column)
        
        logger.info(f"Identified {len(self.numerical_columns)} numerical and {len(self.categorical_columns)} categorical features")
    
    def create_preprocessing_pipeline(self) -> ColumnTransformer:
        """Create the preprocessing pipeline."""
        # Use the cardinality classification set during fit
        low_cardinality_features = getattr(self, 'low_cardinality_categorical', [])
        high_cardinality_features = getattr(self, 'high_cardinality_categorical', [])
        
        # Numerical pipeline
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Low cardinality categorical pipeline
        low_card_categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # High cardinality categorical pipeline
        high_card_categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('label_encoder', LabelEncoder())
        ])
        
        # Combine all pipelines
        transformers = []
        if self.numerical_columns:
            transformers.append(('num', numerical_pipeline, self.numerical_columns))
        if low_cardinality_features:
            transformers.append(('cat_low', low_card_categorical_pipeline, low_cardinality_features))
        if high_cardinality_features:
            transformers.append(('cat_high', high_card_categorical_pipeline, high_cardinality_features))
        
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
        
        return preprocessor
    
    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """Fit the preprocessor on training data."""
        logger.info("Starting preprocessing pipeline fitting...")
        
        # Identify feature types
        self.identify_feature_types(df)
        
        # Update cardinality classification
        low_cardinality_features = []
        high_cardinality_features = []
        
        for col in self.categorical_columns:
            if df[col].nunique() <= self.high_cardinality_threshold:
                low_cardinality_features.append(col)
            else:
                high_cardinality_features.append(col)
        
        # Store categorical columns classification
        self.low_cardinality_categorical = low_cardinality_features
        self.high_cardinality_categorical = high_cardinality_features
        
        # Create preprocessing pipeline with proper feature classification
        self.preprocessor = self._create_preprocessing_pipeline_with_features(
            low_cardinality_features, high_cardinality_features
        )
        
        # Prepare features for fitting
        X = df.drop(columns=[self.target_column] if self.target_column in df.columns else [])
        
        # Fit the preprocessor
        self.preprocessor.fit(X)
        
        # Store feature names for later use
        self.feature_columns = X.columns.tolist()
        
        logger.info("Preprocessing pipeline fitted successfully")
        return self
    
    def _create_preprocessing_pipeline_with_features(self, low_cardinality_features: List[str],
                                                   high_cardinality_features: List[str]) -> ColumnTransformer:
        """Create preprocessing pipeline with explicitly provided feature lists."""
        # Numerical pipeline
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Low cardinality categorical pipeline
        low_card_categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # High cardinality categorical pipeline
        high_card_categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('label_encoder', LabelEncoder())
        ])
        
        # Combine all pipelines
        transformers = []
        if self.numerical_columns:
            transformers.append(('num', numerical_pipeline, self.numerical_columns))
        if low_cardinality_features:
            transformers.append(('cat_low', low_card_categorical_pipeline, low_cardinality_features))
        if high_cardinality_features:
            transformers.append(('cat_high', high_card_categorical_pipeline, high_cardinality_features))
        
        if not transformers:
            # If no transformers, create a passthrough
            transformers.append(('passthrough', 'passthrough', self.numerical_columns + self.categorical_columns))
        
        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
        
        return preprocessor
    
    def transform(self, df: pd.DataFrame, include_target: bool = False) -> tuple:
        """Transform data using fitted preprocessor."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted first")
        
        # Prepare features
        X = df.drop(columns=[self.target_column] if self.target_column in df.columns else [])
        
        # Transform features
        X_transformed = self.preprocessor.transform(X)
        
        # Handle target if requested
        y_transformed = None
        if include_target and self.target_column in df.columns:
            y_transformed = self._encode_target(df[self.target_column])
        
        return X_transformed, y_transformed
    
    def _encode_target(self, y: pd.Series):
        """Encode target variable."""
        if y.dtype == 'object' or y.dtype.name == 'category':
            if self.target_encoder is None:
                self.target_encoder = LabelEncoder()
                y_encoded = self.target_encoder.fit_transform(y.astype(str))
            else:
                y_encoded = self.target_encoder.transform(y.astype(str))
            
            class_mapping = dict(zip(
                self.target_encoder.classes_, 
                self.target_encoder.transform(self.target_encoder.classes_)
            ))
            logger.info(f"Target classes: {class_mapping}")
            return y_encoded
        
        return y.values
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after preprocessing."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted first")
        
        try:
            # Try to get feature names from the preprocessor
            feature_names = []
            
            for name, transformer, columns in self.preprocessor.transformers_:
                if name == 'num':
                    feature_names.extend([f"num_{col}" for col in columns])
                elif name == 'cat_low':
                    if hasattr(transformer.named_steps['onehot'], 'get_feature_names_out'):
                        onehot_features = transformer.named_steps['onehot'].get_feature_names_out(columns)
                        feature_names.extend(onehot_features)
                    else:
                        # Fallback for older sklearn versions
                        feature_names.extend([f"cat_low_{col}_{i}" for col in columns for i in range(10)])
                elif name == 'cat_high':
                    feature_names.extend([f"cat_high_{col}" for col in columns])
            
            return feature_names
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            # Return generic names
            n_features = self.preprocessor.transform(pd.DataFrame(columns=self.feature_columns)).shape[1]
            return [f"feature_{i}" for i in range(n_features)]
    
    def get_preprocessing_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate preprocessing report."""
        return {
            "original_data": {
                "total_records": len(df),
                "total_features": len(df.columns),
                "missing_values": df.isnull().sum().sum(),
                "duplicate_records": df.duplicated().sum()
            },
            "feature_breakdown": {
                "numerical_features": len(self.numerical_columns) if self.numerical_columns else 0,
                "categorical_features": len(self.categorical_columns) if self.categorical_columns else 0,
                "low_cardinality_categorical": len(getattr(self, 'low_cardinality_categorical', [])),
                "high_cardinality_categorical": len(getattr(self, 'high_cardinality_categorical', []))
            },
            "transformation_steps": [
                "missing_value_imputation",
                "numerical_scaling",
                "categorical_encoding"
            ]
        }
    
    def save_preprocessor(self, filepath: str) -> None:
        """Save the fitted preprocessor."""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted first")
        
        preprocessor_data = {
            'preprocessor': self.preprocessor,
            'feature_columns': self.feature_columns,
            'numerical_columns': self.numerical_columns,
            'categorical_columns': self.categorical_columns,
            'target_column': self.target_column,
            'target_encoder': getattr(self, 'target_encoder', None)
        }
        
        joblib.dump(preprocessor_data, filepath)
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str) -> None:
        """Load a fitted preprocessor."""
        preprocessor_data = joblib.load(filepath)
        
        self.preprocessor = preprocessor_data['preprocessor']
        self.feature_columns = preprocessor_data['feature_columns']
        self.numerical_columns = preprocessor_data['numerical_columns']
        self.categorical_columns = preprocessor_data['categorical_columns']
        self.target_column = preprocessor_data['target_column']
        self.target_encoder = preprocessor_data.get('target_encoder')
        
        logger.info(f"Preprocessor loaded from {filepath}")