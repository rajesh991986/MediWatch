import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union
import logging
from pathlib import Path

from .data_preprocessor import DataPreprocessor
from .feature_engineer import FeatureEngineer
from .data_validator import DataValidator, create_validation_config_for_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLflowPipelineTracker:
    """MLflow integration for MediWatch preprocessing pipeline."""
    
    def __init__(self, experiment_name: str = "MediWatch_Preprocessing", tracking_uri: str = None):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.run_id = None
        self.experiment_id = None
        
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        
        try:
            self.experiment_id = mlflow.create_experiment(experiment_name)
        except mlflow.exceptions.MlflowException:
            self.experiment_id = mlflow.get_experiment_by_name(experiment_name).experiment_id
        
        mlflow.set_experiment(experiment_name)
        logger.info(f"Initialized MLflow tracker for experiment: {experiment_name}")
    
    def start_run(self, run_name: str = None, tags: Dict[str, str] = None) -> str:
        """Start a new MLflow run."""
        if run_name is None:
            run_name = f"preprocessing_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        default_tags = {
            "pipeline_type": "preprocessing",
            "framework": "scikit-learn",
            "domain": "healthcare"
        }
        
        if tags:
            default_tags.update(tags)
        
        mlflow.start_run(run_name=run_name, tags=default_tags)
        self.run_id = mlflow.active_run().info.run_id
        
        logger.info(f"Started MLflow run: {run_name} (ID: {self.run_id})")
        return self.run_id
    
    def log_dataset_info(self, df: pd.DataFrame, dataset_name: str = "training_data") -> None:
        """Log dataset information and statistics."""
        dataset_stats = {
            f"{dataset_name}_shape": f"{df.shape[0]}x{df.shape[1]}",
            f"{dataset_name}_records": df.shape[0],
            f"{dataset_name}_features": df.shape[1],
            f"{dataset_name}_missing_values": int(df.isnull().sum().sum()),
            f"{dataset_name}_duplicate_records": int(df.duplicated().sum()),
            f"{dataset_name}_memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        # Data type distribution
        dtype_counts = df.dtypes.value_counts().to_dict()
        for dtype, count in dtype_counts.items():
            dataset_stats[f"{dataset_name}_dtype_{str(dtype)}"] = int(count)
        
        # Log parameters
        for key, value in dataset_stats.items():
            mlflow.log_param(key, value)
        
        # Log dataset profile as artifact
        profile = {
            "dataset_name": dataset_name,
            "shape": df.shape,
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_summary": df.isnull().sum().to_dict(),
            "numerical_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist()
        }
        
        profile_path = f"dataset_profile_{dataset_name}.json"
        with open(profile_path, 'w') as f:
            json.dump(profile, f, indent=2, default=str)
        
        mlflow.log_artifact(profile_path, "dataset_profiles")
        Path(profile_path).unlink()
        
        logger.info(f"Logged dataset info for {dataset_name}")
    
    def log_validation_results(self, validation_report: Dict[str, Any]) -> None:
        """Log data validation results."""
        summary = validation_report.get("validation_summary", {})
        
        # Log validation metrics
        mlflow.log_metrics({
            "validation_total": summary.get("total_validations", 0),
            "validation_errors": summary.get("errors", 0),
            "validation_warnings": summary.get("warnings", 0),
            "validation_info": summary.get("info", 0),
            "validation_failed": summary.get("failed_validations", 0)
        })
        
        # Log validation status
        mlflow.log_param("validation_status", summary.get("overall_status", "UNKNOWN"))
        
        # Save detailed validation report
        validation_path = "validation_report.json"
        with open(validation_path, 'w') as f:
            json.dump(validation_report, f, indent=2, default=str)
        
        mlflow.log_artifact(validation_path, "validation_reports")
        Path(validation_path).unlink()
        
        logger.info("Logged validation results to MLflow")
    
    def log_preprocessing_results(self, preprocessing_report: Dict[str, Any]) -> None:
        """Log data preprocessing results."""
        # Log preprocessing metrics
        original_data = preprocessing_report.get("original_data", {})
        feature_breakdown = preprocessing_report.get("feature_breakdown", {})
        
        mlflow.log_metrics({
            "preprocessing_original_records": original_data.get("total_records", 0),
            "preprocessing_original_features": original_data.get("total_features", 0),
            "preprocessing_missing_values": original_data.get("missing_values", 0),
            "preprocessing_duplicate_records": original_data.get("duplicate_records", 0),
            "preprocessing_numerical_features": feature_breakdown.get("numerical_features", 0),
            "preprocessing_categorical_features": feature_breakdown.get("categorical_features", 0)
        })
        
        # Log transformation steps
        steps = preprocessing_report.get("transformation_steps", [])
        mlflow.log_param("preprocessing_steps_list", ", ".join(steps))
        
        # Save preprocessing report
        preprocessing_path = "preprocessing_report.json"
        with open(preprocessing_path, 'w') as f:
            json.dump(preprocessing_report, f, indent=2, default=str)
        
        mlflow.log_artifact(preprocessing_path, "preprocessing_reports")
        Path(preprocessing_path).unlink()
        
        logger.info("Logged preprocessing results to MLflow")
    
    def log_feature_engineering_results(self, engineering_report: Dict[str, Any]) -> None:
        """Log feature engineering results."""
        # Log feature engineering metrics
        mlflow.log_metrics({
            "fe_original_features": engineering_report.get("original_features", 0),
            "fe_total_after_engineering": engineering_report.get("total_features_after_engineering", 0),
            "fe_final_selected_features": engineering_report.get("final_selected_features", 0),
            "fe_interaction_features": engineering_report.get("interaction_features_created", 0),
            "fe_domain_features": engineering_report.get("domain_features_created", 0)
        })
        
        # Log feature engineering steps
        steps = engineering_report.get("steps_applied", [])
        mlflow.log_param("feature_engineering_steps_list", ", ".join(steps))
        
        # Log selected features
        selected_features = engineering_report.get("selected_features_list", [])
        if selected_features:
            mlflow.log_param("selected_features_count", len(selected_features))
            
            # Save selected features list
            features_path = "selected_features.json"
            with open(features_path, 'w') as f:
                json.dump(selected_features, f, indent=2)
            
            mlflow.log_artifact(features_path, "feature_lists")
            Path(features_path).unlink()
        
        # Save engineering report
        engineering_path = "feature_engineering_report.json"
        with open(engineering_path, 'w') as f:
            json.dump(engineering_report, f, indent=2, default=str)
        
        mlflow.log_artifact(engineering_path, "feature_engineering_reports")
        Path(engineering_path).unlink()
        
        logger.info("Logged feature engineering results to MLflow")
    
    def log_model_artifacts(self, preprocessor: DataPreprocessor = None, 
                           feature_engineer: FeatureEngineer = None,
                           validator: DataValidator = None,
                           artifact_path: str = "models") -> None:
        """Log fitted pipeline components as MLflow artifacts."""
        artifacts_logged = []
        
        if preprocessor and preprocessor.preprocessor:
            preprocessor_path = "fitted_preprocessor.joblib"
            preprocessor.save_preprocessor(preprocessor_path)
            mlflow.log_artifact(preprocessor_path, artifact_path)
            Path(preprocessor_path).unlink()
            artifacts_logged.append("preprocessor")
        
        if feature_engineer:
            feature_engineer_path = "fitted_feature_engineer.joblib"
            feature_engineer.save_feature_engineer(feature_engineer_path)
            mlflow.log_artifact(feature_engineer_path, artifact_path)
            Path(feature_engineer_path).unlink()
            artifacts_logged.append("feature_engineer")
        
        # Log sklearn models separately for MLflow model registry (skip if using file storage)
        tracking_uri = mlflow.get_tracking_uri()
        use_model_registry = not tracking_uri.startswith('file:')
        
        if preprocessor and preprocessor.preprocessor:
            if use_model_registry:
                try:
                    mlflow.sklearn.log_model(
                        sk_model=preprocessor.preprocessor,
                        artifact_path="sklearn_preprocessor",
                        registered_model_name=f"MediWatch_Preprocessor"
                    )
                    artifacts_logged.append("sklearn_preprocessor")
                except Exception as e:
                    logger.warning(f"Could not log to model registry: {e}")
            else:
                mlflow.sklearn.log_model(
                    sk_model=preprocessor.preprocessor,
                    artifact_path="sklearn_preprocessor"
                )
                artifacts_logged.append("sklearn_preprocessor")
        
        if feature_engineer and hasattr(feature_engineer, 'feature_selector') and feature_engineer.feature_selector:
            if use_model_registry:
                try:
                    mlflow.sklearn.log_model(
                        sk_model=feature_engineer.feature_selector,
                        artifact_path="sklearn_feature_selector",
                        registered_model_name=f"MediWatch_FeatureSelector"
                    )
                    artifacts_logged.append("sklearn_feature_selector")
                except Exception as e:
                    logger.warning(f"Could not log to model registry: {e}")
            else:
                mlflow.sklearn.log_model(
                    sk_model=feature_engineer.feature_selector,
                    artifact_path="sklearn_feature_selector"
                )
                artifacts_logged.append("sklearn_feature_selector")
        
        mlflow.log_param("logged_artifacts", ", ".join(artifacts_logged))
        logger.info(f"Logged {len(artifacts_logged)} model artifacts to MLflow")
    
    def end_run(self, status: str = "FINISHED") -> str:
        """End the current MLflow run."""
        if self.run_id:
            mlflow.end_run(status=status)
            logger.info(f"Ended MLflow run: {self.run_id}")
            run_id = self.run_id
            self.run_id = None
            return run_id
        return None

class MLflowIntegratedPipeline:
    """Complete preprocessing pipeline with integrated MLflow tracking."""
    
    def __init__(self, 
                 experiment_name: str = "MediWatch_Preprocessing",
                 tracking_uri: str = None,
                 target_column: str = 'readmitted'):
        
        self.target_column = target_column
        self.mlflow_tracker = MLflowPipelineTracker(experiment_name, tracking_uri)
        self.validator = DataValidator()
        self.preprocessor = DataPreprocessor(target_column)
        self.feature_engineer = FeatureEngineer(target_column)
        
        # Pipeline state
        self.validation_report = None
        self.preprocessing_report = None
        self.engineering_report = None
        self.final_dataset = None
        
    def run_complete_pipeline(self, 
                            df: pd.DataFrame,
                            run_name: str = None,
                            validation_config: Dict[str, Any] = None,
                            feature_engineering_params: Dict[str, Any] = None,
                            save_artifacts: bool = True,
                            tags: Dict[str, str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Run the complete preprocessing pipeline with MLflow tracking."""
        
        # Start MLflow run
        run_id = self.mlflow_tracker.start_run(run_name, tags)
        
        try:
            # Log original dataset
            self.mlflow_tracker.log_dataset_info(df, "original_dataset")
            
            # Step 1: Data Validation
            logger.info("Step 1: Running data validation...")
            if validation_config is None:
                validation_config = create_validation_config_for_dataset(df)
            
            self.validation_report = self.validator.run_comprehensive_validation(
                df, self.target_column, validation_config
            )
            self.mlflow_tracker.log_validation_results(self.validation_report)
            
            # Log validation config parameters
            for key, value in validation_config.items():
                if isinstance(value, dict):
                    mlflow.log_param(f"validation_config_{key}_count", len(value))
                else:
                    mlflow.log_param(f"validation_config_{key}", str(value))
            
            # Step 2: Data Preprocessing
            logger.info("Step 2: Running data preprocessing...")
            self.preprocessor.fit(df)
            
            # Get preprocessing report
            self.preprocessing_report = self.preprocessor.get_preprocessing_report(df)
            self.mlflow_tracker.log_preprocessing_results(self.preprocessing_report)
            
            # Transform data
            X_preprocessed, y_preprocessed = self.preprocessor.transform(df, include_target=True)
            
            # Convert back to DataFrame for feature engineering
            feature_names = self.preprocessor.get_feature_names()
            df_preprocessed = pd.DataFrame(X_preprocessed, columns=feature_names)
            if y_preprocessed is not None:
                df_preprocessed[self.target_column] = y_preprocessed
            
            # Log preprocessed dataset
            self.mlflow_tracker.log_dataset_info(df_preprocessed, "preprocessed_dataset")
            
            # Step 3: Feature Engineering
            logger.info("Step 3: Running feature engineering...")
            fe_params = feature_engineering_params or {
                'create_interactions': True,
                'create_polynomial': True,
                'create_domain': True,
                'create_statistical': True,
                'create_encoding': True,
                'select_features': True,
                'selection_method': 'chi2',
                'max_features': 50
            }
            
            # Log feature engineering parameters
            for key, value in fe_params.items():
                mlflow.log_param(f"fe_{key}", value)
            
            df_engineered, self.engineering_report = self.feature_engineer.fit_transform(
                df_preprocessed, **fe_params
            )
            self.mlflow_tracker.log_feature_engineering_results(self.engineering_report)
            
            # Log final dataset
            self.mlflow_tracker.log_dataset_info(df_engineered, "final_dataset")
            self.final_dataset = df_engineered
            
            # Step 4: Log Pipeline Summary
            pipeline_summary = self._create_pipeline_summary()
            mlflow.log_params(pipeline_summary)
            
            # Step 5: Save Model Artifacts
            if save_artifacts:
                self.mlflow_tracker.log_model_artifacts(
                    self.preprocessor, 
                    self.feature_engineer, 
                    self.validator
                )
            
            # Log pipeline completion metrics
            mlflow.log_metrics({
                "pipeline_success": 1.0,
                "total_processing_steps": 3,
                "data_quality_score": self._calculate_data_quality_score()
            })
            
            logger.info("Complete preprocessing pipeline finished successfully")
            return df_engineered, self._create_complete_report()
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            mlflow.log_param("pipeline_error", str(e))
            mlflow.log_metric("pipeline_success", 0.0)
            raise
        
        finally:
            self.mlflow_tracker.end_run()
    
    def _create_pipeline_summary(self) -> Dict[str, Any]:
        """Create summary parameters for the complete pipeline."""
        summary = {
            "pipeline_version": "1.0.0",
            "target_column": self.target_column,
            "timestamp": datetime.now().isoformat()
        }
        
        if self.validation_report:
            summary["validation_status"] = self.validation_report["validation_summary"]["overall_status"]
        
        if self.preprocessing_report:
            summary["preprocessing_steps_count"] = len(self.preprocessing_report.get("transformation_steps", []))
        
        if self.engineering_report:
            summary["feature_engineering_steps_count"] = len(self.engineering_report.get("steps_applied", []))
        
        return summary
    
    def _calculate_data_quality_score(self) -> float:
        """Calculate overall data quality score based on validation results."""
        if not self.validation_report:
            return 0.5  # Unknown quality
        
        summary = self.validation_report["validation_summary"]
        total = summary.get("total_validations", 1)
        errors = summary.get("errors", 0)
        warnings = summary.get("warnings", 0)
        
        # Quality score based on validation results
        error_penalty = errors / total if total > 0 else 0
        warning_penalty = (warnings / total) * 0.5 if total > 0 else 0
        
        quality_score = max(0.0, 1.0 - error_penalty - warning_penalty)
        return quality_score
    
    def _create_complete_report(self) -> Dict[str, Any]:
        """Create comprehensive pipeline report."""
        return {
            "pipeline_info": {
                "run_id": self.mlflow_tracker.run_id,
                "experiment_name": self.mlflow_tracker.experiment_name,
                "target_column": self.target_column,
                "completed_at": datetime.now().isoformat()
            },
            "validation_report": self.validation_report,
            "preprocessing_report": self.preprocessing_report,
            "feature_engineering_report": self.engineering_report,
            "data_quality_score": self._calculate_data_quality_score(),
            "pipeline_summary": self._create_pipeline_summary()
        }

def create_mlflow_pipeline(experiment_name: str = "MediWatch_Preprocessing",
                          tracking_uri: str = None,
                          target_column: str = 'readmitted') -> MLflowIntegratedPipeline:
    """Factory function to create MLflow integrated pipeline."""
    return MLflowIntegratedPipeline(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        target_column=target_column
    )

def run_pipeline_with_tracking(df: pd.DataFrame,
                             experiment_name: str = "MediWatch_Preprocessing",
                             run_name: str = None,
                             target_column: str = 'readmitted',
                             **pipeline_kwargs) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convenience function to run complete pipeline with MLflow tracking."""
    pipeline = create_mlflow_pipeline(experiment_name, target_column=target_column)
    
    return pipeline.run_complete_pipeline(
        df=df,
        run_name=run_name,
        **pipeline_kwargs
    )