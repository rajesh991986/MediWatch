#!/usr/bin/env python3
"""
MediWatch MLOps Pipeline - Airflow DAG
Orchestrates the complete ML lifecycle including data preprocessing, model training,
hyperparameter optimization, deployment, and monitoring.
"""

from datetime import datetime, timedelta
import sys
import os
import pandas as pd
import mlflow
import json
import requests
from pathlib import Path

from airflow import DAG
from airflow.operators.python_operator import PythonOperator
from airflow.operators.bash_operator import BashOperator
from airflow.operators.dummy_operator import DummyOperator
from airflow.sensors.filesystem import FileSensor
from airflow.models import Variable
from airflow.utils.task_group import TaskGroup

# DAG configuration
default_args = {
    'owner': 'mediwatch-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'mediwatch_ml_pipeline',
    default_args=default_args,
    description='Complete MLOps Pipeline for MediWatch Patient Readmission Prediction',
    schedule_interval='@daily',
    catchup=False,
    tags=['mlops', 'healthcare', 'mediwatch', 'production'],
    max_active_runs=1
)

# Configuration
MLFLOW_TRACKING_URI = "http://mlflow-server:5000"
TARGET_COLUMN = "readmitted"
EXPERIMENT_NAME = "MediWatch_Production_Airflow"
DATA_PATH = "/opt/airflow/data/diabetic_data.csv"
MODEL_OUTPUT_PATH = "/opt/airflow/models"

def data_ingestion_task(**context):
    """Task 1: Data ingestion and validation."""
    import sys
    sys.path.append('/opt/airflow')
    
    from preprocessing import DataValidator, create_validation_config_for_dataset
    
    print("Starting data ingestion...")
    
    # Load data
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Validate data
    validator = DataValidator()
    validation_config = create_validation_config_for_dataset(df)
    validation_report = validator.run_comprehensive_validation(df, TARGET_COLUMN, validation_config)
    
    # Store validation results
    validation_results = {
        'dataset_shape': df.shape,
        'validation_status': validation_report['validation_summary']['overall_status'],
        'total_validations': validation_report['validation_summary']['total_validations'],
        'errors': validation_report['validation_summary']['errors'],
        'warnings': validation_report['validation_summary']['warnings']
    }
    
    # Push results to XCom for next tasks
    context['task_instance'].xcom_push(key='validation_results', value=validation_results)
    context['task_instance'].xcom_push(key='data_path', value=DATA_PATH)
    
    print(f"Data ingestion completed. Status: {validation_results['validation_status']}")
    return validation_results

def preprocessing_task(**context):
    """Task 2: Data preprocessing with MLflow tracking."""
    import sys
    sys.path.append('/opt/airflow')
    
    from preprocessing import create_mlflow_pipeline
    import mlflow
    
    print("Starting data preprocessing...")
    
    # Get data path from previous task
    data_path = context['task_instance'].xcom_pull(key='data_path', task_ids='data_ingestion')
    df = pd.read_csv(data_path)
    
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    # Create and run preprocessing pipeline
    pipeline = create_mlflow_pipeline(
        experiment_name=EXPERIMENT_NAME,
        tracking_uri=MLFLOW_TRACKING_URI,
        target_column=TARGET_COLUMN
    )
    
    # Run preprocessing only (no feature engineering yet)
    result_df, report = pipeline.run_complete_pipeline(
        df=df,
        run_name=f"airflow_preprocessing_{context['ds']}",
        feature_engineering_params={'select_features': False},  # Skip feature selection for now
        save_artifacts=True,
        tags={'airflow_task': 'preprocessing', 'execution_date': context['ds']}
    )
    
    # Save preprocessed data for next steps
    preprocessed_data_path = f"/opt/airflow/data/preprocessed_data_{context['ds']}.csv"
    result_df.to_csv(preprocessed_data_path, index=False)
    
    preprocessing_results = {
        'input_shape': df.shape,
        'output_shape': result_df.shape,
        'data_quality_score': report['data_quality_score'],
        'preprocessed_data_path': preprocessed_data_path,
        'run_id': report['pipeline_info']['run_id']
    }
    
    # Push results to XCom
    context['task_instance'].xcom_push(key='preprocessing_results', value=preprocessing_results)
    
    print(f"Preprocessing completed: {df.shape} -> {result_df.shape}")
    return preprocessing_results

def hyperparameter_optimization_task(**context):
    """Task 3: Large-scale hyperparameter optimization."""
    import sys
    sys.path.append('/opt/airflow')
    
    # This would typically use RayTune, but for demo we'll simulate HPO
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
    import mlflow
    import mlflow.sklearn
    
    print("Starting hyperparameter optimization...")
    
    # Get preprocessed data
    preprocessing_results = context['task_instance'].xcom_pull(key='preprocessing_results', task_ids='preprocessing')
    df = pd.read_csv(preprocessing_results['preprocessed_data_path'])
    
    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    # Prepare data for training
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Encode target if it's categorical
    from sklearn.preprocessing import LabelEncoder
    if y.dtype == 'object':
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # HPO configurations (simplified for Airflow demo - in production would use RayTune)
    models_config = {
        'random_forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'logistic_regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
    }
    
    best_models = {}
    best_score = 0
    best_model_info = None
    
    for model_name, config in models_config.items():
        with mlflow.start_run(run_name=f"airflow_hpo_{model_name}_{context['ds']}", nested=True):
            print(f"Optimizing {model_name}...")
            
            # Perform grid search (simplified HPO)
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=3,  # Reduced for demo
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            
            # Get best model
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0.0
            
            # Log to MLflow
            mlflow.log_params(grid_search.best_params_)
            mlflow.log_metrics({
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'roc_auc': auc,
                'cv_best_score': grid_search.best_score_
            })
            
            # Log model
            mlflow.sklearn.log_model(
                best_model, 
                f"model_{model_name}",
                registered_model_name=f"MediWatch_{model_name}"
            )
            
            best_models[model_name] = {
                'model': best_model,
                'score': auc,
                'run_id': mlflow.active_run().info.run_id,
                'metrics': {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'roc_auc': auc
                }
            }
            
            # Track best model
            if auc > best_score:
                best_score = auc
                best_model_info = {
                    'model_name': model_name,
                    'run_id': mlflow.active_run().info.run_id,
                    'score': auc,
                    'metrics': best_models[model_name]['metrics']
                }
            
            print(f"{model_name} optimization completed. AUC: {auc:.4f}")
    
    # Push best model info to XCom
    context['task_instance'].xcom_push(key='best_model_info', value=best_model_info)
    context['task_instance'].xcom_push(key='hpo_results', value={k: v['metrics'] for k, v in best_models.items()})
    
    print(f"HPO completed. Best model: {best_model_info['model_name']} (AUC: {best_score:.4f})")
    return best_model_info

def drift_detection_task(**context):
    """Task 4: Drift detection using reference and current data."""
    print("Starting drift detection...")
    
    # In a real scenario, this would compare current data with reference data
    # For this demo, we'll simulate drift detection
    
    import numpy as np
    
    # Simulate drift detection results
    drift_detected = np.random.choice([True, False], p=[0.2, 0.8])  # 20% chance of drift
    drift_score = np.random.uniform(0.0, 1.0)
    
    drift_results = {
        'drift_detected': drift_detected,
        'drift_score': drift_score,
        'drift_threshold': 0.1,
        'recommendation': 'retrain' if drift_detected else 'no_action',
        'check_date': context['ds']
    }
    
    # Log drift results to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    with mlflow.start_run(run_name=f"airflow_drift_detection_{context['ds']}"):
        mlflow.log_params({
            'drift_threshold': drift_results['drift_threshold'],
            'check_date': context['ds']
        })
        
        mlflow.log_metrics({
            'drift_score': drift_score,
            'drift_detected': 1.0 if drift_detected else 0.0
        })
        
        mlflow.set_tag('task_type', 'drift_detection')
    
    # Push results to XCom
    context['task_instance'].xcom_push(key='drift_results', value=drift_results)
    
    print(f"Drift detection completed. Drift detected: {drift_detected}, Score: {drift_score:.4f}")
    return drift_results

def model_deployment_decision(**context):
    """Task 5: Decide whether to deploy model based on performance and drift."""
    print("Making deployment decision...")
    
    # Get results from previous tasks
    hpo_results = context['task_instance'].xcom_pull(key='best_model_info', task_ids='hyperparameter_optimization')
    drift_results = context['task_instance'].xcom_pull(key='drift_results', task_ids='drift_detection')
    
    # Decision logic
    should_deploy = False
    deployment_reason = ""
    
    if hpo_results['score'] > 0.75:  # Good performance threshold
        if drift_results['recommendation'] == 'retrain':
            should_deploy = True
            deployment_reason = "High performance model with drift detected - deploying retrained model"
        elif not drift_results['drift_detected']:
            should_deploy = True
            deployment_reason = "High performance model with no drift - safe deployment"
    else:
        deployment_reason = f"Model performance too low ({hpo_results['score']:.4f}) - skipping deployment"
    
    deployment_decision = {
        'should_deploy': should_deploy,
        'reason': deployment_reason,
        'model_score': hpo_results['score'],
        'drift_detected': drift_results['drift_detected'],
        'decision_date': context['ds']
    }
    
    # Log decision to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    with mlflow.start_run(run_name=f"airflow_deployment_decision_{context['ds']}"):
        mlflow.log_params(deployment_decision)
        mlflow.set_tag('task_type', 'deployment_decision')
    
    context['task_instance'].xcom_push(key='deployment_decision', value=deployment_decision)
    
    print(f"Deployment decision: {should_deploy} - {deployment_reason}")
    return deployment_decision

def jenkins_deployment_trigger(**context):
    """Task 6: Trigger Jenkins deployment if decision is positive."""
    print("Checking deployment trigger...")
    
    deployment_decision = context['task_instance'].xcom_pull(key='deployment_decision', task_ids='deployment_decision')
    
    if not deployment_decision['should_deploy']:
        print("Deployment not needed - skipping Jenkins trigger")
        return {'status': 'skipped', 'reason': deployment_decision['reason']}
    
    # In production, this would trigger Jenkins
    # For demo, we'll simulate the Jenkins call
    jenkins_url = Variable.get("jenkins_url", default_var="http://jenkins:8080")
    jenkins_job = "deploy-mediwatch"
    
    print(f"Triggering Jenkins deployment: {jenkins_url}/job/{jenkins_job}/build")
    
    # Simulate Jenkins trigger (in production, use requests.post)
    try:
        # requests.post(f"{jenkins_url}/job/{jenkins_job}/build", 
        #               auth=('user', 'token'))
        
        # For demo purposes, simulate successful trigger
        trigger_result = {
            'status': 'triggered',
            'jenkins_url': jenkins_url,
            'job_name': jenkins_job,
            'trigger_time': context['ts'],
            'model_run_id': context['task_instance'].xcom_pull(key='best_model_info', task_ids='hyperparameter_optimization')['run_id']
        }
        
        print("Jenkins deployment triggered successfully")
        
    except Exception as e:
        trigger_result = {
            'status': 'failed',
            'error': str(e),
            'jenkins_url': jenkins_url
        }
        print(f"Jenkins trigger failed: {str(e)}")
    
    # Log to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    with mlflow.start_run(run_name=f"airflow_jenkins_trigger_{context['ds']}"):
        mlflow.log_params(trigger_result)
        mlflow.set_tag('task_type', 'deployment_trigger')
    
    context['task_instance'].xcom_push(key='jenkins_trigger_result', value=trigger_result)
    
    return trigger_result

def monitoring_setup_task(**context):
    """Task 7: Setup monitoring dashboard and alerts."""
    print("Setting up monitoring...")
    
    # Get deployment info
    deployment_decision = context['task_instance'].xcom_pull(key='deployment_decision', task_ids='deployment_decision')
    jenkins_result = context['task_instance'].xcom_pull(key='jenkins_trigger_result', task_ids='jenkins_deployment')
    
    if not deployment_decision['should_deploy']:
        print("No deployment - monitoring setup skipped")
        return {'status': 'skipped'}
    
    # Setup monitoring configuration (would integrate with Evidently in production)
    monitoring_config = {
        'monitoring_enabled': True,
        'drift_threshold': 0.1,
        'performance_threshold': 0.7,
        'alert_email': Variable.get("alert_email", default_var="admin@mediwatch.com"),
        'monitoring_frequency': 'hourly',
        'setup_date': context['ds']
    }
    
    # Log monitoring setup
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    with mlflow.start_run(run_name=f"airflow_monitoring_setup_{context['ds']}"):
        mlflow.log_params(monitoring_config)
        mlflow.set_tag('task_type', 'monitoring_setup')
    
    context['task_instance'].xcom_push(key='monitoring_config', value=monitoring_config)
    
    print("Monitoring setup completed")
    return monitoring_config

def pipeline_summary_task(**context):
    """Task 8: Generate pipeline execution summary."""
    print("Generating pipeline summary...")
    
    # Collect results from all tasks
    validation_results = context['task_instance'].xcom_pull(key='validation_results', task_ids='data_ingestion')
    preprocessing_results = context['task_instance'].xcom_pull(key='preprocessing_results', task_ids='preprocessing')
    hpo_results = context['task_instance'].xcom_pull(key='best_model_info', task_ids='hyperparameter_optimization')
    drift_results = context['task_instance'].xcom_pull(key='drift_results', task_ids='drift_detection')
    deployment_decision = context['task_instance'].xcom_pull(key='deployment_decision', task_ids='deployment_decision')
    jenkins_result = context['task_instance'].xcom_pull(key='jenkins_trigger_result', task_ids='jenkins_deployment')
    monitoring_config = context['task_instance'].xcom_pull(key='monitoring_config', task_ids='monitoring_setup')
    
    # Create comprehensive summary
    pipeline_summary = {
        'execution_date': context['ds'],
        'dag_run_id': context['dag_run'].dag_id,
        'pipeline_status': 'completed',
        'validation': validation_results,
        'preprocessing': preprocessing_results,
        'hyperparameter_optimization': hpo_results,
        'drift_detection': drift_results,
        'deployment_decision': deployment_decision,
        'jenkins_deployment': jenkins_result,
        'monitoring': monitoring_config,
        'total_execution_time': str(datetime.now() - context['dag_run'].start_date),
        'mlflow_experiment': EXPERIMENT_NAME
    }
    
    # Log final summary to MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    with mlflow.start_run(run_name=f"airflow_pipeline_summary_{context['ds']}"):
        mlflow.log_params({
            'pipeline_status': pipeline_summary['pipeline_status'],
            'execution_date': context['ds'],
            'dag_run_id': context['dag_run'].dag_id
        })
        
        mlflow.log_metrics({
            'data_quality_score': preprocessing_results['data_quality_score'],
            'best_model_score': hpo_results['score'],
            'drift_score': drift_results['drift_score'],
            'pipeline_success': 1.0
        })
        
        # Save detailed summary as artifact
        summary_path = f"/tmp/pipeline_summary_{context['ds']}.json"
        with open(summary_path, 'w') as f:
            json.dump(pipeline_summary, f, indent=2, default=str)
        
        mlflow.log_artifact(summary_path, "pipeline_summaries")
        
        mlflow.set_tag('task_type', 'pipeline_summary')
    
    print("Pipeline execution summary completed")
    print(f"Best model: {hpo_results['model_name']} (AUC: {hpo_results['score']:.4f})")
    print(f"Deployment: {deployment_decision['should_deploy']} - {deployment_decision['reason']}")
    
    return pipeline_summary

# Create task groups for better organization
with TaskGroup("data_processing", dag=dag) as data_processing_group:
    
    # Data ingestion task
    data_ingestion = PythonOperator(
        task_id='data_ingestion',
        python_callable=data_ingestion_task,
        dag=dag,
    )
    
    # Preprocessing task  
    preprocessing = PythonOperator(
        task_id='preprocessing',
        python_callable=preprocessing_task,
        dag=dag,
    )
    
    data_ingestion >> preprocessing

with TaskGroup("model_training", dag=dag) as model_training_group:
    
    # HPO task
    hyperparameter_optimization = PythonOperator(
        task_id='hyperparameter_optimization',
        python_callable=hyperparameter_optimization_task,
        dag=dag,
    )

with TaskGroup("deployment_pipeline", dag=dag) as deployment_group:
    
    # Drift detection
    drift_detection = PythonOperator(
        task_id='drift_detection',
        python_callable=drift_detection_task,
        dag=dag,
    )
    
    # Deployment decision
    deployment_decision = PythonOperator(
        task_id='deployment_decision',
        python_callable=model_deployment_decision,
        dag=dag,
    )
    
    # Jenkins deployment trigger
    jenkins_deployment = PythonOperator(
        task_id='jenkins_deployment',
        python_callable=jenkins_deployment_trigger,
        dag=dag,
    )
    
    # Monitoring setup
    monitoring_setup = PythonOperator(
        task_id='monitoring_setup',
        python_callable=monitoring_setup_task,
        dag=dag,
    )
    
    drift_detection >> deployment_decision >> jenkins_deployment >> monitoring_setup

# Pipeline summary task
pipeline_summary = PythonOperator(
    task_id='pipeline_summary',
    python_callable=pipeline_summary_task,
    dag=dag,
)

# Define task dependencies
data_processing_group >> model_training_group >> deployment_group >> pipeline_summary