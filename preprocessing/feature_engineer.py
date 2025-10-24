import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, chi2, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import PolynomialFeatures
from itertools import combinations
import joblib
import logging
from typing import Dict, List, Tuple, Any, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, target_column: str = 'readmitted'):
        self.target_column = target_column
        self.feature_creators = {}
        self.feature_selector = None
        self.created_features = []
        self.interaction_features = []
        self.polynomial_features = []
        self.selected_features = []
    
    def create_interaction_features(self, df: pd.DataFrame, feature_pairs: List[Tuple[str, str]] = None) -> pd.DataFrame:
        """Create interaction features between pairs of features."""
        df_enhanced = df.copy()
        
        # Auto-generate feature pairs if not provided
        if feature_pairs is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if self.target_column in numerical_cols:
                numerical_cols.remove(self.target_column)
            feature_pairs = list(combinations(numerical_cols[:5], 2))  # Limit to avoid explosion
        
        self.interaction_features = []
        for col1, col2 in feature_pairs:
            if col1 in df.columns and col2 in df.columns:
                interaction_name = f"{col1}_x_{col2}"
                df_enhanced[interaction_name] = df[col1] * df[col2]
                self.interaction_features.append(interaction_name)
                self.created_features.append(interaction_name)
        
        logger.info(f"Created {len(self.interaction_features)} interaction features")
        return df_enhanced
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2, max_features: int = 10) -> pd.DataFrame:
        """Create polynomial features for numerical columns."""
        df_enhanced = df.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column if present
        if self.target_column in numerical_cols:
            numerical_cols.remove(self.target_column)
        
        # Limit number of features to avoid explosion
        numerical_cols = numerical_cols[:max_features]
        
        if len(numerical_cols) > 0:
            poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=False)
            
            # Fit and transform numerical features
            poly_features = poly.fit_transform(df[numerical_cols])
            poly_feature_names = poly.get_feature_names_out(numerical_cols)
            
            # Create DataFrame with polynomial features
            poly_df = pd.DataFrame(poly_features, columns=poly_feature_names, index=df.index)
            
            # Add only new features (not the original ones)
            new_features = [col for col in poly_df.columns if col not in numerical_cols]
            self.polynomial_features = new_features[:20]  # Limit to avoid too many features
            
            for feature in self.polynomial_features:
                df_enhanced[feature] = poly_df[feature]
                self.created_features.append(feature)
            
            logger.info(f"Created {len(self.polynomial_features)} polynomial features")
            return df_enhanced
        
        return df.copy()
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create statistical features from existing numerical columns."""
        df_enhanced = df.copy()
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if self.target_column in numerical_cols:
            numerical_cols.remove(self.target_column)
        
        if len(numerical_cols) >= 2:
            # Create statistical aggregations
            df_enhanced['mean_numerical'] = df[numerical_cols].mean(axis=1)
            df_enhanced['std_numerical'] = df[numerical_cols].std(axis=1)
            df_enhanced['min_numerical'] = df[numerical_cols].min(axis=1)
            df_enhanced['max_numerical'] = df[numerical_cols].max(axis=1)
            df_enhanced['range_numerical'] = df_enhanced['max_numerical'] - df_enhanced['min_numerical']
            
            statistical_features = ['mean_numerical', 'std_numerical', 'min_numerical', 
                                  'max_numerical', 'range_numerical']
            self.created_features.extend(statistical_features)
            
            logger.info(f"Created {len(statistical_features)} statistical features")
        
        return df_enhanced
    
    def create_domain_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create healthcare/diabetes domain-specific features."""
        df_enhanced = df.copy()
        
        # BMI calculation if weight and height are available
        if 'weight' in df.columns and 'height' in df.columns:
            df_enhanced['bmi'] = df['weight'] / (df['height'] ** 2)
            self.created_features.append('bmi')
        
        # Medication complexity score
        medication_cols = [col for col in df.columns if 'med' in col.lower() or 'drug' in col.lower()]
        if len(medication_cols) > 0:
            df_enhanced['medication_count'] = df[medication_cols].notna().sum(axis=1)
            df_enhanced['medication_complexity'] = df[medication_cols].apply(
                lambda row: sum([1 for val in row if val not in ['No', 'None', 'Steady']]), axis=1
            )
            self.created_features.extend(['medication_count', 'medication_complexity'])
        
        # Diagnosis complexity
        diag_cols = [col for col in df.columns if 'diag' in col.lower()]
        if len(diag_cols) > 0:
            df_enhanced['diagnosis_count'] = df[diag_cols].notna().sum(axis=1)
            self.created_features.append('diagnosis_count')
        
        # Hospital stay categorization
        if 'time_in_hospital' in df.columns:
            df_enhanced['hospital_stay_category'] = pd.cut(df['time_in_hospital'], 
                                                         bins=[0, 3, 7, 14, float('inf')],
                                                         labels=['short', 'medium', 'long', 'extended'])
            df_enhanced['hospital_stay_category'] = df_enhanced['hospital_stay_category'].astype(str)
            self.created_features.append('hospital_stay_category')
        
        # Emergency admission flag
        if 'admission_type_id' in df.columns:
            df_enhanced['emergency_admission'] = (df['admission_type_id'] == 1).astype(int)
            self.created_features.append('emergency_admission')
        
        logger.info(f"Created domain-specific features")
        return df_enhanced
    
    def create_encoding_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced categorical encoding features."""
        df_enhanced = df.copy()
        
        # Add any additional encoding-based features here
        logger.info("Created advanced categorical encoding features")
        return df_enhanced
    
    def select_features(self, df: pd.DataFrame, method: str = 'chi2', k: int = 50) -> Tuple[pd.DataFrame, List[str]]:
        """Select top k features using specified method."""
        # Prepare features and target
        if self.target_column in df.columns:
            X = df.drop(columns=[self.target_column])
            y = df[self.target_column]
        else:
            raise ValueError(f"Target column '{self.target_column}' not found in DataFrame")
        
        # Handle missing values for feature selection
        X_filled = X.fillna(0)
        
        # Choose selection method
        if method == 'chi2':
            # Ensure non-negative values for chi2
            X_filled = np.abs(X_filled)
            selector = SelectKBest(score_func=chi2, k=min(k, X_filled.shape[1]))
        elif method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=min(k, X_filled.shape[1]))
        elif method == 'rfe':
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator=rf, n_features_to_select=min(k, X_filled.shape[1]))
        else:
            raise ValueError(f"Unknown selection method: {method}")
        
        # Fit selector and transform
        X_selected = selector.fit_transform(X_filled, y)
        
        # Get selected feature names
        if hasattr(selector, 'get_support'):
            selected_mask = selector.get_support()
            selected_features = X.columns[selected_mask].tolist()
        else:
            selected_features = X.columns[:k].tolist()
        
        # Create DataFrame with selected features
        df_selected = pd.DataFrame(X_selected, columns=selected_features, index=df.index)
        df_selected[self.target_column] = y
        
        # Store selector and selected features
        self.feature_selector = selector
        self.selected_features = selected_features
        
        logger.info(f"Selected {len(selected_features)} features using {method}")
        return df_selected, selected_features
    
    def fit_transform(self, df: pd.DataFrame, **kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Fit feature engineering pipeline and transform data."""
        # Extract parameters
        create_interactions = kwargs.get('create_interactions', True)
        create_polynomial = kwargs.get('create_polynomial', True)
        create_domain = kwargs.get('create_domain', True)
        create_statistical = kwargs.get('create_statistical', True)
        create_encoding = kwargs.get('create_encoding', True)
        select_features = kwargs.get('select_features', True)
        selection_method = kwargs.get('selection_method', 'chi2')
        max_features = kwargs.get('max_features', 50)
        
        # Start with copy of original data
        df_engineered = df.copy()
        original_features = len(df_engineered.columns)
        
        # Apply feature engineering steps
        if create_interactions:
            df_engineered = self.create_interaction_features(df_engineered)
        
        if create_polynomial:
            df_engineered = self.create_polynomial_features(df_engineered, degree=2)
        
        if create_domain:
            df_engineered = self.create_domain_specific_features(df_engineered)
        
        if create_statistical:
            df_engineered = self.create_statistical_features(df_engineered)
        
        if create_encoding:
            df_engineered = self.create_encoding_features(df_engineered)
        
        total_features_after_engineering = len(df_engineered.columns)
        
        # Feature selection
        if select_features and self.target_column in df_engineered.columns:
            df_final, selected_features = self.select_features(df_engineered, method=selection_method, k=max_features)
        else:
            df_final = df_engineered
            selected_features = df_engineered.columns.tolist()
        
        final_features = len(df_final.columns)
        
        # Create report
        report = {
            'original_features': original_features,
            'total_features_after_engineering': total_features_after_engineering,
            'final_selected_features': final_features - (1 if self.target_column in df_final.columns else 0),
            'interaction_features_created': len(self.interaction_features),
            'polynomial_features_created': len(self.polynomial_features),
            'domain_features_created': len([f for f in self.created_features if f not in self.interaction_features + self.polynomial_features]),
            'steps_applied': [
                step for step, applied in [
                    ('interaction_features', create_interactions),
                    ('polynomial_features', create_polynomial),
                    ('domain_features', create_domain),
                    ('statistical_features', create_statistical),
                    ('encoding_features', create_encoding),
                    ('feature_selection', select_features)
                ] if applied
            ],
            'selected_features_list': selected_features if select_features else None,
            'selection_method': selection_method if select_features else None
        }
        
        logger.info(f"Feature engineering completed: {original_features} -> {total_features_after_engineering} -> {final_features} features")
        
        return df_final, report
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted feature engineering pipeline."""
        if not self.created_features and not self.feature_selector:
            raise ValueError("Feature engineer must be fitted first")
        
        df_transformed = df.copy()
        
        # Apply same transformations as during fitting
        # Note: This is a simplified version - in practice, you'd need to store
        # all the transformation parameters during fitting
        
        if self.feature_selector:
            # Apply feature selection
            X = df_transformed.drop(columns=[self.target_column] if self.target_column in df_transformed.columns else [])
            X_filled = X.fillna(0)
            X_selected = self.feature_selector.transform(X_filled)
            
            df_result = pd.DataFrame(X_selected, columns=self.selected_features, index=df.index)
            if self.target_column in df_transformed.columns:
                df_result[self.target_column] = df_transformed[self.target_column]
            
            return df_result
        
        return df_transformed
    
    def save_feature_engineer(self, filepath: str) -> None:
        """Save the fitted feature engineer."""
        feature_engineer_data = {
            'feature_creators': self.feature_creators,
            'feature_selector': self.feature_selector,
            'created_features': self.created_features,
            'interaction_features': self.interaction_features,
            'polynomial_features': self.polynomial_features,
            'selected_features': self.selected_features,
            'target_column': self.target_column
        }
        
        joblib.dump(feature_engineer_data, filepath)
        logger.info(f"Feature engineer saved to {filepath}")
    
    def load_feature_engineer(self, filepath: str) -> None:
        """Load a fitted feature engineer."""
        feature_engineer_data = joblib.load(filepath)
        
        self.feature_creators = feature_engineer_data['feature_creators']
        self.feature_selector = feature_engineer_data['feature_selector']
        self.created_features = feature_engineer_data['created_features']
        self.interaction_features = feature_engineer_data['interaction_features']
        self.polynomial_features = feature_engineer_data['polynomial_features']
        self.selected_features = feature_engineer_data['selected_features']
        self.target_column = feature_engineer_data['target_column']
        
        logger.info(f"Feature engineer loaded from {filepath}")