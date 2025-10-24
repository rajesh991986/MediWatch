#!/usr/bin/env python3
"""
MediWatch Drift Detection and Monitoring System
Implements comprehensive data and model drift detection using Evidently
"""

import pandas as pd
import numpy as np
import mlflow
import json
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import warnings
warnings.filterwarnings('ignore')

# Evidently imports
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import *
from evidently.test_suite import TestSuite
from evidently.tests import *

# Add preprocessing to path
sys.path.append('/opt/airflow/preprocessing')
sys.path.append('/opt/airflow')
sys.path.append('.')

from preprocessing import DataPreprocessor, FeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MediWatchDriftDetector:
    """Comprehensive drift detection system for MediWatch using Evidently."""
    
    def __init__(self, mlflow_tracking_uri: str = None, reference_data_path: str = None):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.reference_data_path = reference_data_path
        self.reference_data = None
        self.column_mapping = None
        self.preprocessor = None
        self.drift_thresholds = {
            'psi_threshold': 0.1,
            'ks_test_threshold': 0.05,
            'chi2_threshold': 0.05,
            'model_drift_threshold': 0.1
        }
        
        # Setup MLflow
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        
        # Initialize Evidently components
        self._setup_column_mapping()
        
    def _setup_column_mapping(self) -> None:
        """Setup column mapping for Evidently reports."""
        self.column_mapping = ColumnMapping()
        
        # Define categorical and numerical features based on diabetes dataset
        self.numerical_features = [
            'admission_type_id', 'discharge_disposition_id', 'admission_source_id',
            'time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
            'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses'
        ]
        
        self.categorical_features = [
            'race', 'gender', 'age', 'diag_1', 'diag_2', 'diag_3',
            'max_glu_serum', 'A1Cresult', 'metformin', 'repaglinide', 'nateglinide',
            'chlorpropamide', 'glimepiride', 'acetohexamide', 'glipizide', 'glyburide',
            'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol',
            'troglitazone', 'tolazamide', 'examide', 'citoglipton', 'insulin',
            'glyburide-metformin', 'glipizide-metformin', 'glimepiride-pioglitazone',
            'metformin-rosiglitazone', 'metformin-pioglitazone', 'change', 'diabetesMed'
        ]
        
        self.column_mapping.target = 'readmitted'
        self.column_mapping.prediction = 'prediction'
        self.column_mapping.numerical_features = self.numerical_features
        self.column_mapping.categorical_features = self.categorical_features
    
    def load_reference_data(self, reference_data_path: str = None) -> pd.DataFrame:
        """Load reference dataset for drift comparison."""
        if reference_data_path:
            self.reference_data_path = reference_data_path
        
        if not self.reference_data_path:
            raise ValueError("Reference data path not provided")
        
        if not Path(self.reference_data_path).exists():
            raise FileNotFoundError(f"Reference data not found: {self.reference_data_path}")
        
        self.reference_data = pd.read_csv(self.reference_data_path)
        logger.info(f"Loaded reference data: {self.reference_data.shape}")
        
        return self.reference_data
    
    def load_preprocessor(self, preprocessor_path: str = None) -> DataPreprocessor:
        """Load the same preprocessor used in production."""
        if preprocessor_path and Path(preprocessor_path).exists():
            self.preprocessor = DataPreprocessor()
            self.preprocessor.load_preprocessor(preprocessor_path)
            logger.info(f"Loaded preprocessor from: {preprocessor_path}")
        else:
            logger.warning("No preprocessor loaded - using raw data for drift detection")
        
        return self.preprocessor
    
    def apply_same_transformations(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the same transformations used in production."""
        if self.preprocessor is None:
            logger.warning("No preprocessor available - returning original data")
            return data
        
        try:
            # Apply preprocessing (without target)
            X_transformed, _ = self.preprocessor.transform(data, include_target=False)
            
            # Convert back to DataFrame with feature names
            feature_names = self.preprocessor.get_feature_names()
            df_transformed = pd.DataFrame(X_transformed, columns=feature_names, index=data.index)
            
            # Add target back if present
            if self.column_mapping.target in data.columns:
                df_transformed[self.column_mapping.target] = data[self.column_mapping.target]
            
            return df_transformed
            
        except Exception as e:
            logger.error(f"Transformation failed: {e}")
            return data
    
    def calculate_psi(self, reference_data: pd.Series, current_data: pd.Series, 
                     n_bins: int = 10) -> float:
        """Calculate Population Stability Index (PSI)."""
        try:
            # Handle continuous variables by binning
            if reference_data.dtype in ['float64', 'int64']:
                # Create bins based on reference data
                bins = np.histogram_bin_edges(reference_data.dropna(), bins=n_bins)
                ref_binned = pd.cut(reference_data, bins=bins, include_lowest=True, duplicates='drop')
                cur_binned = pd.cut(current_data, bins=bins, include_lowest=True, duplicates='drop')
                
                ref_dist = ref_binned.value_counts(normalize=True, dropna=False)
                cur_dist = cur_binned.value_counts(normalize=True, dropna=False)
            else:
                # For categorical variables
                ref_dist = reference_data.value_counts(normalize=True, dropna=False)
                cur_dist = current_data.value_counts(normalize=True, dropna=False)
            
            # Align distributions
            all_categories = ref_dist.index.union(cur_dist.index)
            ref_dist = ref_dist.reindex(all_categories, fill_value=0.001)  # Small epsilon to avoid log(0)
            cur_dist = cur_dist.reindex(all_categories, fill_value=0.001)
            
            # Calculate PSI
            psi = np.sum((cur_dist - ref_dist) * np.log(cur_dist / ref_dist))
            
            return float(psi)
            
        except Exception as e:
            logger.warning(f"PSI calculation failed for column: {e}")
            return 0.0
    
    def detect_data_drift(self, current_data: pd.DataFrame, 
                         reference_data: pd.DataFrame = None) -> Dict[str, Any]:
        """Detect data drift using multiple statistical tests."""
        
        if reference_data is None:
            if self.reference_data is None:
                raise ValueError("No reference data available")
            reference_data = self.reference_data
        
        logger.info("Starting data drift detection...")
        
        # Apply same transformations to both datasets
        reference_transformed = self.apply_same_transformations(reference_data)
        current_transformed = self.apply_same_transformations(current_data)
        
        # Create Evidently report
        data_drift_report = Report(metrics=[
            DataDriftPreset(),
            DatasetDriftMetric(),
            DatasetMissingValuesMetric(),
            DatasetCorrelationsMetric()
        ])
        
        data_drift_report.run(
            reference_data=reference_transformed,
            current_data=current_transformed,
            column_mapping=self.column_mapping
        )
        
        # Extract drift results
        report_dict = data_drift_report.as_dict()
        
        # Calculate custom drift metrics
        drift_results = {
            'drift_detection_timestamp': datetime.now().isoformat(),
            'reference_data_size': len(reference_data),
            'current_data_size': len(current_data),
            'evidently_results': report_dict,
            'custom_drift_metrics': {},
            'drift_summary': {
                'overall_drift_detected': False,
                'drifted_features': [],
                'drift_score': 0.0
            }
        }
        
        # Calculate PSI for each feature
        common_features = set(reference_transformed.columns) & set(current_transformed.columns)
        common_features.discard(self.column_mapping.target)
        
        psi_results = {}
        ks_results = {}
        drifted_features = []
        drift_scores = []
        
        for feature in common_features:
            if feature in reference_transformed.columns and feature in current_transformed.columns:
                # PSI calculation
                psi_score = self.calculate_psi(
                    reference_transformed[feature], 
                    current_transformed[feature]
                )
                psi_results[feature] = psi_score
                
                # KS Test for numerical features
                if feature in self.numerical_features:
                    from scipy import stats
                    try:
                        ks_stat, ks_pvalue = stats.ks_2samp(
                            reference_transformed[feature].dropna(),
                            current_transformed[feature].dropna()
                        )
                        ks_results[feature] = {
                            'ks_statistic': float(ks_stat),
                            'p_value': float(ks_pvalue)
                        }
                        
                        # Check for drift
                        if ks_pvalue < self.drift_thresholds['ks_test_threshold']:
                            drifted_features.append(feature)
                            
                    except Exception as e:
                        logger.warning(f"KS test failed for {feature}: {e}")
                
                # Check PSI threshold
                if psi_score > self.drift_thresholds['psi_threshold']:
                    if feature not in drifted_features:
                        drifted_features.append(feature)
                
                drift_scores.append(psi_score)
        
        # Update results
        drift_results['custom_drift_metrics'] = {
            'psi_scores': psi_results,
            'ks_test_results': ks_results,
            'average_psi_score': float(np.mean(list(psi_results.values()))),
            'max_psi_score': float(np.max(list(psi_results.values()))),
            'features_above_psi_threshold': [f for f, score in psi_results.items() 
                                           if score > self.drift_thresholds['psi_threshold']]
        }
        
        drift_results['drift_summary'] = {
            'overall_drift_detected': len(drifted_features) > 0,
            'drifted_features': drifted_features,
            'drift_score': float(np.mean(drift_scores)) if drift_scores else 0.0,
            'drifted_feature_count': len(drifted_features),
            'total_features_checked': len(common_features)
        }
        
        logger.info(f"Data drift detection completed. Drifted features: {len(drifted_features)}")
        
        return drift_results
    
    def detect_model_drift(self, current_data: pd.DataFrame, model_predictions: pd.Series,
                          reference_data: pd.DataFrame = None, 
                          reference_predictions: pd.Series = None) -> Dict[str, Any]:
        """Detect model performance drift."""
        
        logger.info("Starting model drift detection...")
        
        if reference_data is None:
            reference_data = self.reference_data
        
        # Create dataset with predictions
        current_with_pred = current_data.copy()
        current_with_pred['prediction'] = model_predictions
        
        reference_with_pred = reference_data.copy()
        if reference_predictions is not None:
            reference_with_pred['prediction'] = reference_predictions
        else:
            # Generate mock predictions for reference data if not provided
            logger.warning("No reference predictions provided - using mock predictions")
            reference_with_pred['prediction'] = np.random.choice(
                current_with_pred['prediction'].unique(), 
                size=len(reference_data)
            )
        
        # Model performance report
        model_performance_report = Report(metrics=[
            ClassificationPreset(),
            TargetDriftPreset(),
            ModelPerformancePreset()
        ])
        
        try:
            model_performance_report.run(
                reference_data=reference_with_pred,
                current_data=current_with_pred,
                column_mapping=self.column_mapping
            )
            
            report_dict = model_performance_report.as_dict()
            
            model_drift_results = {
                'model_drift_timestamp': datetime.now().isoformat(),
                'evidently_model_results': report_dict,
                'custom_model_metrics': self._calculate_custom_model_metrics(
                    reference_with_pred, current_with_pred
                )
            }
            
            logger.info("Model drift detection completed")
            return model_drift_results
            
        except Exception as e:
            logger.error(f"Model drift detection failed: {e}")
            return {
                'model_drift_timestamp': datetime.now().isoformat(),
                'error': str(e),
                'custom_model_metrics': {}
            }
    
    def _calculate_custom_model_metrics(self, reference_data: pd.DataFrame, 
                                      current_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate custom model performance metrics."""
        metrics = {}
        
        try:
            # Prediction distribution drift
            ref_pred_dist = reference_data['prediction'].value_counts(normalize=True)
            cur_pred_dist = current_data['prediction'].value_counts(normalize=True)
            
            # Calculate prediction drift using PSI
            prediction_psi = self.calculate_psi(
                reference_data['prediction'], 
                current_data['prediction']
            )
            
            metrics['prediction_distribution_psi'] = prediction_psi
            metrics['prediction_drift_detected'] = prediction_psi > self.drift_thresholds['psi_threshold']
            
            # If we have actual target values, calculate performance metrics
            if (self.column_mapping.target in reference_data.columns and 
                self.column_mapping.target in current_data.columns):
                
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                
                # Reference performance
                ref_accuracy = accuracy_score(
                    reference_data[self.column_mapping.target], 
                    reference_data['prediction']
                )
                
                # Current performance  
                cur_accuracy = accuracy_score(
                    current_data[self.column_mapping.target], 
                    current_data['prediction']
                )
                
                metrics['reference_accuracy'] = float(ref_accuracy)
                metrics['current_accuracy'] = float(cur_accuracy)
                metrics['accuracy_drift'] = float(abs(cur_accuracy - ref_accuracy))
                metrics['performance_degradation'] = cur_accuracy < ref_accuracy
                
        except Exception as e:
            logger.warning(f"Custom model metrics calculation failed: {e}")
        
        return metrics
    
    def create_comprehensive_drift_report(self, current_data: pd.DataFrame,
                                        model_predictions: pd.Series = None,
                                        reference_data: pd.DataFrame = None) -> Dict[str, Any]:
        """Create comprehensive drift detection report."""
        
        logger.info("Creating comprehensive drift report...")
        
        if reference_data is None:
            if self.reference_data is None:
                self.load_reference_data()
            reference_data = self.reference_data
        
        # Data drift detection
        data_drift_results = self.detect_data_drift(current_data, reference_data)
        
        # Model drift detection (if predictions provided)
        model_drift_results = {}
        if model_predictions is not None:
            model_drift_results = self.detect_model_drift(
                current_data, model_predictions, reference_data
            )
        
        # Combine results
        comprehensive_report = {
            'report_metadata': {
                'generation_timestamp': datetime.now().isoformat(),
                'reference_data_size': len(reference_data),
                'current_data_size': len(current_data),
                'drift_detection_config': self.drift_thresholds,
                'preprocessing_applied': self.preprocessor is not None
            },
            'data_drift': data_drift_results,
            'model_drift': model_drift_results,
            'overall_assessment': self._create_overall_assessment(
                data_drift_results, model_drift_results
            )
        }
        
        return comprehensive_report
    
    def _create_overall_assessment(self, data_drift_results: Dict[str, Any], 
                                 model_drift_results: Dict[str, Any]) -> Dict[str, Any]:
        """Create overall drift assessment and recommendations."""
        
        assessment = {
            'overall_drift_status': 'no_drift',
            'drift_severity': 'low',
            'recommendations': [],
            'action_required': False,
            'priority': 'low'
        }
        
        # Analyze data drift
        data_drift_detected = data_drift_results['drift_summary']['overall_drift_detected']
        drifted_feature_count = data_drift_results['drift_summary']['drifted_feature_count']
        drift_score = data_drift_results['drift_summary']['drift_score']
        
        # Analyze model drift
        model_drift_detected = False
        if 'custom_model_metrics' in model_drift_results:
            model_metrics = model_drift_results['custom_model_metrics']
            model_drift_detected = model_metrics.get('prediction_drift_detected', False)
        
        # Overall assessment logic
        if data_drift_detected or model_drift_detected:
            assessment['overall_drift_status'] = 'drift_detected'
            assessment['action_required'] = True
            
            # Determine severity
            if drifted_feature_count >= 5 or drift_score > 0.3:
                assessment['drift_severity'] = 'high'
                assessment['priority'] = 'high'
                assessment['recommendations'].extend([
                    "Immediate model retraining required",
                    "Investigate data collection processes",
                    "Review feature engineering pipeline"
                ])
            elif drifted_feature_count >= 2 or drift_score > 0.15:
                assessment['drift_severity'] = 'medium'
                assessment['priority'] = 'medium'
                assessment['recommendations'].extend([
                    "Schedule model retraining within 7 days",
                    "Monitor affected features closely",
                    "Validate data quality"
                ])
            else:
                assessment['drift_severity'] = 'low'
                assessment['priority'] = 'low'
                assessment['recommendations'].extend([
                    "Monitor trend over time",
                    "Consider retraining if drift persists"
                ])
        else:
            assessment['recommendations'].append("No drift detected - continue monitoring")
        
        return assessment
    
    def generate_drift_dashboard(self, comprehensive_report: Dict[str, Any], 
                               output_dir: str = "monitoring_reports") -> str:
        """Generate HTML dashboard for drift monitoring."""
        
        Path(output_dir).mkdir(exist_ok=True, parents=True)
        
        # Create HTML dashboard
        dashboard_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>MediWatch Drift Monitoring Dashboard</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f8ff; padding: 20px; border-radius: 8px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 8px; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background: #f9f9f9; border-radius: 5px; }}
                .alert-high {{ background-color: #ffebee; border-left: 4px solid #f44336; }}
                .alert-medium {{ background-color: #fff3e0; border-left: 4px solid #ff9800; }}
                .alert-low {{ background-color: #e8f5e8; border-left: 4px solid #4caf50; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🏥 MediWatch Drift Monitoring Dashboard</h1>
                <p><strong>Generated:</strong> {comprehensive_report['report_metadata']['generation_timestamp']}</p>
                <p><strong>Data Comparison:</strong> {comprehensive_report['report_metadata']['reference_data_size']} reference samples vs {comprehensive_report['report_metadata']['current_data_size']} current samples</p>
            </div>
            
            <div class="section alert-{comprehensive_report['overall_assessment']['drift_severity']}">
                <h2>🎯 Overall Assessment</h2>
                <div class="metric">
                    <strong>Status:</strong> {comprehensive_report['overall_assessment']['overall_drift_status'].replace('_', ' ').title()}
                </div>
                <div class="metric">
                    <strong>Severity:</strong> {comprehensive_report['overall_assessment']['drift_severity'].title()}
                </div>
                <div class="metric">
                    <strong>Priority:</strong> {comprehensive_report['overall_assessment']['priority'].title()}
                </div>
                <div class="metric">
                    <strong>Action Required:</strong> {'Yes' if comprehensive_report['overall_assessment']['action_required'] else 'No'}
                </div>
                
                <h3>Recommendations:</h3>
                <ul>
                    {"".join(f"<li>{rec}</li>" for rec in comprehensive_report['overall_assessment']['recommendations'])}
                </ul>
            </div>
            
            <div class="section">
                <h2>📊 Data Drift Summary</h2>
                <div class="metric">
                    <strong>Drift Detected:</strong> {'Yes' if comprehensive_report['data_drift']['drift_summary']['overall_drift_detected'] else 'No'}
                </div>
                <div class="metric">
                    <strong>Drifted Features:</strong> {comprehensive_report['data_drift']['drift_summary']['drifted_feature_count']}
                </div>
                <div class="metric">
                    <strong>Drift Score:</strong> {comprehensive_report['data_drift']['drift_summary']['drift_score']:.4f}
                </div>
                
                <h3>Affected Features:</h3>
                <p>{', '.join(comprehensive_report['data_drift']['drift_summary']['drifted_features']) if comprehensive_report['data_drift']['drift_summary']['drifted_features'] else 'None'}</p>
                
                <h3>PSI Scores (Top 10):</h3>
                <table border="1" style="border-collapse: collapse; width: 100%;">
                    <tr><th>Feature</th><th>PSI Score</th><th>Status</th></tr>
                    {"".join(f'<tr><td>{feature}</td><td>{score:.4f}</td><td>{"⚠️ Drift" if score > 0.1 else "✅ OK"}</td></tr>' 
                             for feature, score in sorted(comprehensive_report['data_drift']['custom_drift_metrics']['psi_scores'].items(), 
                                                         key=lambda x: x[1], reverse=True)[:10])}
                </table>
            </div>
            
            <div class="section">
                <h2>🎯 Model Performance Drift</h2>
                {self._generate_model_drift_html(comprehensive_report.get('model_drift', {}))}
            </div>
            
            <div class="section">
                <h2>⚙️ Configuration</h2>
                <p><strong>PSI Threshold:</strong> {self.drift_thresholds['psi_threshold']}</p>
                <p><strong>KS Test Threshold:</strong> {self.drift_thresholds['ks_test_threshold']}</p>
                <p><strong>Preprocessing Applied:</strong> {'Yes' if self.preprocessor else 'No'}</p>
            </div>
        </body>
        </html>
        """
        
        # Save dashboard
        dashboard_path = Path(output_dir) / f"drift_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        with open(dashboard_path, 'w') as f:
            f.write(dashboard_html)
        
        logger.info(f"Drift dashboard saved to: {dashboard_path}")
        return str(dashboard_path)
    
    def _generate_model_drift_html(self, model_drift_results: Dict[str, Any]) -> str:
        """Generate HTML section for model drift results."""
        if not model_drift_results or 'custom_model_metrics' not in model_drift_results:
            return "<p>No model drift analysis performed</p>"
        
        metrics = model_drift_results['custom_model_metrics']
        
        html = f"""
        <div class="metric">
            <strong>Prediction Distribution PSI:</strong> {metrics.get('prediction_distribution_psi', 'N/A')}
        </div>
        """
        
        if 'reference_accuracy' in metrics:
            html += f"""
            <div class="metric">
                <strong>Reference Accuracy:</strong> {metrics['reference_accuracy']:.4f}
            </div>
            <div class="metric">
                <strong>Current Accuracy:</strong> {metrics['current_accuracy']:.4f}
            </div>
            <div class="metric">
                <strong>Accuracy Drift:</strong> {metrics['accuracy_drift']:.4f}
            </div>
            """
        
        return html
    
    def log_drift_results_to_mlflow(self, comprehensive_report: Dict[str, Any], 
                                   experiment_name: str = "MediWatch_Monitoring") -> str:
        """Log drift detection results to MLflow."""
        
        try:
            mlflow.set_experiment(experiment_name)
            
            with mlflow.start_run(run_name=f"drift_monitoring_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                
                # Log parameters
                mlflow.log_params({
                    'reference_data_size': comprehensive_report['report_metadata']['reference_data_size'],
                    'current_data_size': comprehensive_report['report_metadata']['current_data_size'],
                    'preprocessing_applied': comprehensive_report['report_metadata']['preprocessing_applied']
                })
                
                # Log thresholds
                mlflow.log_params(self.drift_thresholds)
                
                # Log drift metrics
                data_drift = comprehensive_report['data_drift']
                mlflow.log_metrics({
                    'overall_drift_detected': 1.0 if data_drift['drift_summary']['overall_drift_detected'] else 0.0,
                    'drifted_feature_count': data_drift['drift_summary']['drifted_feature_count'],
                    'total_features_checked': data_drift['drift_summary']['total_features_checked'],
                    'drift_score': data_drift['drift_summary']['drift_score'],
                    'average_psi_score': data_drift['custom_drift_metrics']['average_psi_score'],
                    'max_psi_score': data_drift['custom_drift_metrics']['max_psi_score']
                })
                
                # Log model drift metrics if available
                if 'model_drift' in comprehensive_report and comprehensive_report['model_drift']:
                    model_metrics = comprehensive_report['model_drift'].get('custom_model_metrics', {})
                    for key, value in model_metrics.items():
                        if isinstance(value, (int, float)):
                            mlflow.log_metric(f"model_{key}", value)
                
                # Log overall assessment
                assessment = comprehensive_report['overall_assessment']
                mlflow.log_params({
                    'overall_drift_status': assessment['overall_drift_status'],
                    'drift_severity': assessment['drift_severity'],
                    'priority': assessment['priority'],
                    'action_required': assessment['action_required']
                })
                
                # Log detailed report as artifact
                report_path = "/tmp/comprehensive_drift_report.json"
                with open(report_path, 'w') as f:
                    json.dump(comprehensive_report, f, indent=2, default=str)
                
                mlflow.log_artifact(report_path, "drift_reports")
                
                # Set tags
                mlflow.set_tags({
                    'monitoring_type': 'drift_detection',
                    'drift_status': assessment['overall_drift_status'],
                    'severity': assessment['drift_severity'],
                    'framework': 'evidently'
                })
                
                run_id = mlflow.active_run().info.run_id
                logger.info(f"Drift results logged to MLflow run: {run_id}")
                return run_id
                
        except Exception as e:
            logger.error(f"Failed to log drift results to MLflow: {e}")
            return None
    
    def run_continuous_monitoring(self, current_data_path: str, 
                                 model_predictions_path: str = None,
                                 output_dir: str = "monitoring_reports") -> Dict[str, Any]:
        """Run continuous monitoring pipeline."""
        
        logger.info("Starting continuous monitoring pipeline...")
        
        # Load current data
        current_data = pd.read_csv(current_data_path)
        logger.info(f"Loaded current data: {current_data.shape}")
        
        # Load model predictions if provided
        model_predictions = None
        if model_predictions_path and Path(model_predictions_path).exists():
            predictions_df = pd.read_csv(model_predictions_path)
            model_predictions = predictions_df['prediction'] if 'prediction' in predictions_df.columns else None
        
        # Generate comprehensive report
        comprehensive_report = self.create_comprehensive_drift_report(
            current_data, model_predictions
        )
        
        # Generate dashboard
        dashboard_path = self.generate_drift_dashboard(comprehensive_report, output_dir)
        
        # Log to MLflow
        mlflow_run_id = self.log_drift_results_to_mlflow(comprehensive_report)
        
        # Add paths to report
        comprehensive_report['output_files'] = {
            'dashboard_path': dashboard_path,
            'mlflow_run_id': mlflow_run_id
        }
        
        logger.info("Continuous monitoring pipeline completed")
        
        return comprehensive_report

def create_monitoring_pipeline(reference_data_path: str, mlflow_tracking_uri: str = None,
                             preprocessor_path: str = None) -> MediWatchDriftDetector:
    """Factory function to create drift detection pipeline."""
    
    detector = MediWatchDriftDetector(mlflow_tracking_uri, reference_data_path)
    
    # Load reference data and preprocessor
    detector.load_reference_data()
    if preprocessor_path:
        detector.load_preprocessor(preprocessor_path)
    
    return detector

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MediWatch Drift Detection")
    parser.add_argument("--reference-data", required=True, help="Path to reference dataset")
    parser.add_argument("--current-data", required=True, help="Path to current dataset") 
    parser.add_argument("--predictions", help="Path to model predictions CSV")
    parser.add_argument("--preprocessor", help="Path to fitted preprocessor")
    parser.add_argument("--mlflow-uri", help="MLflow tracking URI")
    parser.add_argument("--output-dir", default="monitoring_reports", help="Output directory for reports")
    
    args = parser.parse_args()
    
    # Create drift detector
    detector = create_monitoring_pipeline(
        reference_data_path=args.reference_data,
        mlflow_tracking_uri=args.mlflow_uri,
        preprocessor_path=args.preprocessor
    )
    
    # Run monitoring
    results = detector.run_continuous_monitoring(
        current_data_path=args.current_data,
        model_predictions_path=args.predictions,
        output_dir=args.output_dir
    )
    
    print("🎯 Monitoring Results:")
    print(f"📊 Drift Status: {results['overall_assessment']['overall_drift_status']}")
    print(f"⚠️  Severity: {results['overall_assessment']['drift_severity']}")
    print(f"🚨 Action Required: {results['overall_assessment']['action_required']}")
    print(f"📋 Drifted Features: {len(results['data_drift']['drift_summary']['drifted_features'])}")
    print(f"📈 Dashboard: {results['output_files']['dashboard_path']}")
    
    if results['overall_assessment']['action_required']:
        print("\n🔥 RECOMMENDATIONS:")
        for rec in results['overall_assessment']['recommendations']:
            print(f"   • {rec}")