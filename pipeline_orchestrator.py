#!/usr/bin/env python3
"""
MLflow Pipeline Orchestrator for MediWatch
Provides scheduling, monitoring, and management of preprocessing pipelines.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.tracking
from datetime import datetime, timedelta
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import time
from concurrent.futures import ThreadPoolExecutor, Future
import argparse

# Add preprocessing to path
sys.path.append('.')
from preprocessing import MLflowIntegratedPipeline, create_mlflow_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PipelineOrchestrator:
    """Orchestrates and manages MLflow preprocessing pipelines."""
    
    def __init__(self, tracking_uri: str = None, default_experiment: str = "MediWatch_Production"):
        self.tracking_uri = tracking_uri
        self.default_experiment = default_experiment
        self.scheduled_pipelines = {}
        self.running_pipelines = {}
        self.pipeline_configs = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Setup MLflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            logger.info(f"Set MLflow tracking URI to: {tracking_uri}")
        else:
            logger.info("Using default MLflow tracking URI")
    
    def register_pipeline_config(self, config_name: str, config: Dict[str, Any]) -> None:
        """Register a pipeline configuration for later use."""
        required_fields = ['data_source', 'target_column', 'experiment_name']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Pipeline config missing required field: {field}")
        
        # Set defaults
        config.setdefault('validation_config', None)
        config.setdefault('feature_engineering_params', {
            'create_interactions': True,
            'create_polynomial': True,
            'create_domain': True,
            'create_statistical': True,
            'create_encoding': True,
            'select_features': True,
            'selection_method': 'chi2',
            'max_features': 50
        })
        config.setdefault('save_artifacts', True)
        config.setdefault('tags', {})
        
        self.pipeline_configs[config_name] = config
        logger.info(f"Registered pipeline configuration: {config_name}")
    
    def run_pipeline(self, config_name: str, run_name: str = None, 
                    data_override: pd.DataFrame = None, 
                    async_execution: bool = False) -> Optional[Future]:
        """Execute a pipeline with specified configuration."""
        
        if config_name not in self.pipeline_configs:
            raise ValueError(f"Unknown pipeline configuration: {config_name}")
        
        config = self.pipeline_configs[config_name].copy()
        
        # Generate run name if not provided
        if run_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"{config_name}_{timestamp}"
        
        # Add orchestrator tags
        config['tags'].update({
            'orchestrator_version': '1.0.0',
            'config_name': config_name,
            'execution_mode': 'async' if async_execution else 'sync'
        })
        
        def _execute_pipeline():
            """Internal pipeline execution function."""
            pipeline_start_time = datetime.now()
            
            try:
                # Load data
                if data_override is not None:
                    df = data_override
                    logger.info(f"Using provided data override with shape: {df.shape}")
                else:
                    df = self._load_data(config['data_source'])
                    logger.info(f"Loaded data from {config['data_source']} with shape: {df.shape}")
                
                # Create and run pipeline
                pipeline = create_mlflow_pipeline(
                    experiment_name=config['experiment_name'],
                    tracking_uri=self.tracking_uri,
                    target_column=config['target_column']
                )
                
                logger.info(f"Starting pipeline execution: {run_name}")
                result_df, report = pipeline.run_complete_pipeline(
                    df=df,
                    run_name=run_name,
                    validation_config=config.get('validation_config'),
                    feature_engineering_params=config['feature_engineering_params'],
                    save_artifacts=config['save_artifacts'],
                    tags=config['tags']
                )
                
                # Log orchestrator metrics
                execution_time = (datetime.now() - pipeline_start_time).total_seconds()
                
                with mlflow.start_run(run_name=f"{run_name}_orchestrator_summary"):
                    mlflow.log_metrics({
                        'orchestrator_execution_time_seconds': execution_time,
                        'orchestrator_input_records': len(df),
                        'orchestrator_output_records': len(result_df),
                        'orchestrator_feature_reduction_ratio': len(result_df.columns) / len(df.columns)
                    })
                    
                    mlflow.log_params({
                        'orchestrator_config_name': config_name,
                        'orchestrator_run_name': run_name,
                        'orchestrator_execution_timestamp': pipeline_start_time.isoformat()
                    })
                
                logger.info(f"Pipeline execution completed: {run_name} (took {execution_time:.2f}s)")
                return {
                    'run_name': run_name,
                    'config_name': config_name,
                    'execution_time': execution_time,
                    'input_shape': df.shape,
                    'output_shape': result_df.shape,
                    'data_quality_score': report['data_quality_score'],
                    'report': report
                }
                
            except Exception as e:
                execution_time = (datetime.now() - pipeline_start_time).total_seconds()
                logger.error(f"Pipeline execution failed: {run_name} - {str(e)}")
                
                # Log failure to MLflow
                try:
                    with mlflow.start_run(run_name=f"{run_name}_orchestrator_failure"):
                        mlflow.log_params({
                            'orchestrator_config_name': config_name,
                            'orchestrator_run_name': run_name,
                            'orchestrator_error': str(e),
                            'orchestrator_execution_timestamp': pipeline_start_time.isoformat()
                        })
                        
                        mlflow.log_metrics({
                            'orchestrator_execution_time_seconds': execution_time,
                            'orchestrator_success': 0.0
                        })
                except Exception:
                    pass  # Don't let MLflow logging errors hide the original error
                
                raise
            
            finally:
                # Clean up running pipelines tracking
                if run_name in self.running_pipelines:
                    del self.running_pipelines[run_name]
        
        # Track running pipeline
        self.running_pipelines[run_name] = {
            'config_name': config_name,
            'start_time': datetime.now(),
            'status': 'running'
        }
        
        if async_execution:
            future = self.executor.submit(_execute_pipeline)
            logger.info(f"Started async pipeline execution: {run_name}")
            return future
        else:
            return _execute_pipeline()
    
    def _load_data(self, data_source: str) -> pd.DataFrame:
        """Load data from various sources."""
        if data_source.endswith('.csv'):
            return pd.read_csv(data_source)
        elif data_source.endswith('.json'):
            return pd.read_json(data_source)
        elif data_source.endswith('.parquet'):
            return pd.read_parquet(data_source)
        else:
            raise ValueError(f"Unsupported data source format: {data_source}")
    
    def schedule_pipeline(self, config_name: str, schedule_spec: str, 
                         timezone: str = 'UTC') -> None:
        """Schedule a pipeline to run at specified intervals."""
        if config_name not in self.pipeline_configs:
            raise ValueError(f"Unknown pipeline configuration: {config_name}")
        
        self.scheduled_pipelines[config_name] = {
            'schedule_spec': schedule_spec,
            'timezone': timezone,
            'last_run': None,
            'next_run': None,
            'enabled': True
        }
        
        logger.info(f"Scheduled pipeline {config_name} with spec: {schedule_spec}")
    
    def get_pipeline_status(self, run_name: str = None) -> Dict[str, Any]:
        """Get status of running or completed pipelines."""
        if run_name:
            if run_name in self.running_pipelines:
                return self.running_pipelines[run_name]
            else:
                return {"status": "not_found"}
        else:
            return {
                "running_pipelines": len(self.running_pipelines),
                "scheduled_pipelines": len(self.scheduled_pipelines),
                "pipeline_configs": len(self.pipeline_configs),
                "active_runs": list(self.running_pipelines.keys())
            }
    
    def get_experiment_summary(self, experiment_name: str = None) -> Dict[str, Any]:
        """Get summary of experiment runs and metrics."""
        if experiment_name is None:
            experiment_name = self.default_experiment
        
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                return {"error": f"Experiment '{experiment_name}' not found"}
            
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            
            if len(runs) == 0:
                return {"experiment": experiment_name, "runs": 0, "message": "No runs found"}
            
            # Calculate summary statistics
            successful_runs = runs[runs['status'] == 'FINISHED']
            failed_runs = runs[runs['status'] == 'FAILED']
            
            summary = {
                "experiment": experiment_name,
                "experiment_id": experiment.experiment_id,
                "total_runs": len(runs),
                "successful_runs": len(successful_runs),
                "failed_runs": len(failed_runs),
                "success_rate": len(successful_runs) / len(runs) * 100 if len(runs) > 0 else 0,
                "latest_run": {
                    "run_id": runs.iloc[0]['run_id'],
                    "start_time": runs.iloc[0]['start_time'],
                    "status": runs.iloc[0]['status']
                } if len(runs) > 0 else None
            }
            
            # Get average metrics from successful runs
            if len(successful_runs) > 0:
                metric_columns = [col for col in successful_runs.columns if col.startswith('metrics.')]
                avg_metrics = {}
                for col in metric_columns:
                    metric_name = col.replace('metrics.', '')
                    avg_metrics[f"avg_{metric_name}"] = successful_runs[col].mean()
                
                summary["average_metrics"] = avg_metrics
            
            return summary
            
        except Exception as e:
            return {"error": f"Failed to get experiment summary: {str(e)}"}
    
    def cleanup_old_runs(self, experiment_name: str = None, days_old: int = 30) -> Dict[str, Any]:
        """Clean up runs older than specified days."""
        if experiment_name is None:
            experiment_name = self.default_experiment
        
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                return {"error": f"Experiment '{experiment_name}' not found"}
            
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            cutoff_date = datetime.now() - timedelta(days=days_old)
            
            old_runs = runs[pd.to_datetime(runs['start_time']) < cutoff_date]
            
            client = mlflow.tracking.MlflowClient()
            deleted_count = 0
            
            for _, run in old_runs.iterrows():
                try:
                    client.delete_run(run['run_id'])
                    deleted_count += 1
                except Exception as e:
                    logger.warning(f"Failed to delete run {run['run_id']}: {e}")
            
            return {
                "experiment": experiment_name,
                "total_runs": len(runs),
                "old_runs_found": len(old_runs),
                "deleted_runs": deleted_count,
                "cutoff_date": cutoff_date.isoformat()
            }
            
        except Exception as e:
            return {"error": f"Failed to cleanup runs: {str(e)}"}
    
    def export_pipeline_results(self, run_id: str, output_path: str) -> Dict[str, Any]:
        """Export pipeline results and artifacts to local directory."""
        try:
            # Create output directory
            output_dir = Path(output_path)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Download all artifacts
            artifacts_path = mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=str(output_dir))
            
            # Get run info
            client = mlflow.tracking.MlflowClient()
            run = client.get_run(run_id)
            
            # Save run metadata
            run_metadata = {
                "run_id": run_id,
                "experiment_id": run.info.experiment_id,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
                "params": run.data.params,
                "metrics": run.data.metrics,
                "tags": run.data.tags
            }
            
            metadata_file = output_dir / "run_metadata.json"
            with open(metadata_file, 'w') as f:
                json.dump(run_metadata, f, indent=2, default=str)
            
            return {
                "run_id": run_id,
                "export_path": str(output_dir),
                "artifacts_downloaded": str(artifacts_path),
                "metadata_saved": str(metadata_file)
            }
            
        except Exception as e:
            return {"error": f"Failed to export pipeline results: {str(e)}"}
    
    def list_available_models(self, experiment_name: str = None) -> List[Dict[str, Any]]:
        """List available trained models from successful runs."""
        if experiment_name is None:
            experiment_name = self.default_experiment
        
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                return []
            
            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string="status = 'FINISHED'"
            )
            
            models = []
            for _, run in runs.iterrows():
                run_id = run['run_id']
                client = mlflow.tracking.MlflowClient()
                
                try:
                    artifacts = client.list_artifacts(run_id)
                    model_artifacts = [art for art in artifacts if 'sklearn' in art.path.lower() or 'models' in art.path.lower()]
                    
                    if model_artifacts:
                        models.append({
                            'run_id': run_id,
                            'run_name': run.get('tags.mlflow.runName', 'Unknown'),
                            'start_time': run['start_time'],
                            'data_quality_score': run.get('metrics.data_quality_score', None),
                            'artifacts': [art.path for art in model_artifacts]
                        })
                except Exception:
                    continue  # Skip runs with artifact issues
            
            return models
            
        except Exception as e:
            logger.error(f"Failed to list available models: {e}")
            return []
    
    def compare_pipeline_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple pipeline runs."""
        client = mlflow.tracking.MlflowClient()
        comparison = {
            "runs": {},
            "comparison_metrics": {}
        }
        
        # Collect data from each run
        for run_id in run_ids:
            try:
                run = client.get_run(run_id)
                comparison["runs"][run_id] = {
                    "status": run.info.status,
                    "start_time": run.info.start_time,
                    "params": run.data.params,
                    "metrics": run.data.metrics,
                    "tags": run.data.tags
                }
            except Exception as e:
                comparison["runs"][run_id] = {"error": str(e)}
        
        # Calculate comparison metrics
        valid_runs = [rid for rid in run_ids if "error" not in comparison["runs"][rid]]
        
        if len(valid_runs) >= 2:
            metrics_to_compare = [
                'data_quality_score', 'fe_final_selected_features', 
                'preprocessing_original_records', 'pipeline_success'
            ]
            
            for metric in metrics_to_compare:
                metric_key = f"metrics.{metric}"
                values = []
                for rid in valid_runs:
                    if metric_key in comparison["runs"][rid]["metrics"]:
                        values.append(float(comparison["runs"][rid]["metrics"][metric_key]))
                
                if values:
                    comparison["comparison_metrics"][metric] = {
                        "min": min(values),
                        "max": max(values),
                        "avg": sum(values) / len(values),
                        "std": np.std(values) if len(values) > 1 else 0
                    }
        
        return comparison
    
    def shutdown(self):
        """Gracefully shutdown the orchestrator."""
        logger.info("Shutting down pipeline orchestrator...")
        
        # Wait for running pipelines to complete (with timeout)
        if self.running_pipelines:
            logger.info(f"Waiting for {len(self.running_pipelines)} running pipelines to complete...")
            timeout = 300  # 5 minutes
            start_time = time.time()
            
            while self.running_pipelines and (time.time() - start_time) < timeout:
                time.sleep(5)
                logger.info(f"Still waiting for {len(self.running_pipelines)} pipelines...")
        
        # Shutdown executor
        self.executor.shutdown(wait=True)
        logger.info("Pipeline orchestrator shutdown complete")

def create_sample_pipeline_configs():
    """Create sample pipeline configurations for demonstration."""
    return {
        "development": {
            "data_source": "data/diabetic_data.csv",
            "target_column": "readmitted",
            "experiment_name": "MediWatch_Development",
            "feature_engineering_params": {
                "create_interactions": True,
                "create_polynomial": False,
                "create_domain": True,
                "create_statistical": True,
                "select_features": True,
                "max_features": 30
            },
            "tags": {"environment": "development", "version": "1.0"}
        },
        "production": {
            "data_source": "data/diabetic_data.csv",
            "target_column": "readmitted", 
            "experiment_name": "MediWatch_Production",
            "feature_engineering_params": {
                "create_interactions": True,
                "create_polynomial": True,
                "create_domain": True,
                "create_statistical": True,
                "create_encoding": True,
                "select_features": True,
                "selection_method": "chi2",
                "max_features": 50
            },
            "tags": {"environment": "production", "version": "1.0"}
        }
    }

def main():
    """CLI interface for the pipeline orchestrator."""
    parser = argparse.ArgumentParser(description="MediWatch MLflow Pipeline Orchestrator")
    parser.add_argument("--tracking-uri", help="MLflow tracking URI")
    parser.add_argument("--experiment", default="MediWatch_Production", help="Default experiment name")
    parser.add_argument("--config", help="Pipeline configuration name to run")
    parser.add_argument("--run-name", help="Custom run name")
    parser.add_argument("--list-configs", action="store_true", help="List available configurations")
    parser.add_argument("--status", action="store_true", help="Show orchestrator status")
    parser.add_argument("--summary", help="Show experiment summary")
    parser.add_argument("--cleanup", type=int, metavar="DAYS", help="Cleanup runs older than N days")
    
    args = parser.parse_args()
    
    # Create orchestrator
    orchestrator = PipelineOrchestrator(
        tracking_uri=args.tracking_uri,
        default_experiment=args.experiment
    )
    
    try:
        # Register sample configurations
        sample_configs = create_sample_pipeline_configs()
        for name, config in sample_configs.items():
            orchestrator.register_pipeline_config(name, config)
        
        if args.list_configs:
            print("Available Pipeline Configurations:")
            for name, config in orchestrator.pipeline_configs.items():
                print(f"  {name}: {config['experiment_name']} -> {config['target_column']}")
            return
        
        if args.status:
            status = orchestrator.get_pipeline_status()
            print("Orchestrator Status:")
            print(json.dumps(status, indent=2))
            return
        
        if args.summary:
            summary = orchestrator.get_experiment_summary(args.summary)
            print("Experiment Summary:")
            print(json.dumps(summary, indent=2, default=str))
            return
        
        if args.cleanup:
            result = orchestrator.cleanup_old_runs(days_old=args.cleanup)
            print("Cleanup Results:")
            print(json.dumps(result, indent=2, default=str))
            return
        
        if args.config:
            if args.config not in orchestrator.pipeline_configs:
                print(f"Error: Configuration '{args.config}' not found")
                print("Available configurations:", list(orchestrator.pipeline_configs.keys()))
                return
            
            print(f"Running pipeline configuration: {args.config}")
            result = orchestrator.run_pipeline(args.config, args.run_name)
            print("Pipeline Results:")
            print(json.dumps(result, indent=2, default=str))
        else:
            print("No action specified. Use --help for available options.")
    
    except KeyboardInterrupt:
        print("\nReceived interrupt signal, shutting down...")
    finally:
        orchestrator.shutdown()

if __name__ == "__main__":
    main()