# MediWatch User Manual

## 🎯 Introduction
Welcome to MediWatch, a complete MLOps platform for predicting patient readmission. This manual provides comprehensive instructions for using all system components, from data scientists to DevOps engineers.

## 👥 User Roles & Permissions

### 🧑‍🔬 Data Scientist
**Primary Tools**: MLflow, Jupyter, Python preprocessing pipeline
**Responsibilities**: Model development, feature engineering, experiment tracking

### 🧑‍💻 ML Engineer  
**Primary Tools**: Airflow, RayTune, MLflow, Docker
**Responsibilities**: Pipeline orchestration, hyperparameter optimization, model deployment

### 🧑‍⚙️ DevOps Engineer
**Primary Tools**: Jenkins, Kubernetes, Docker, monitoring systems
**Responsibilities**: Infrastructure management, CI/CD, deployment, monitoring

### 🏥 Healthcare Professional
**Primary Tools**: FastAPI web interface, monitoring dashboards
**Responsibilities**: Model usage, result interpretation, feedback provision

## 🚀 Getting Started

### Quick Start (5 minutes)
```bash
# 1. Clone and enter project directory
cd MediWatch

# 2. Start all services
export AIRFLOW_UID=$(id -u)
docker-compose -f docker-compose.airflow.yml up -d

# 3. Wait for initialization (check status)
docker-compose -f docker-compose.airflow.yml ps

# 4. Access web interfaces
# • Airflow: http://localhost:8080 (admin/admin)  
# • MLflow: http://localhost:5000
```

## 📊 Data Scientist Workflow

### 1. Exploratory Data Analysis
```bash
# Start Jupyter notebook server
pip3 install jupyter notebook matplotlib seaborn plotly

# Open EDA notebook
jupyter notebook notebooks/01_EDA_and_Data_Preparation.ipynb

# Key analyses to perform:
# • Dataset overview and statistics
# • Missing value patterns  
# • Feature correlation analysis
# • Target variable distribution
# • Outlier detection and treatment
```

### 2. Pipeline Development & Testing
```python
# Interactive pipeline development
from preprocessing import create_mlflow_pipeline
import pandas as pd

# Load your data
df = pd.read_csv('data/diabetic_data.csv')

# Create and configure pipeline
pipeline = create_mlflow_pipeline(
    experiment_name="Your_Experiment",
    target_column='readmitted'
)

# Run with custom parameters
result_df, report = pipeline.run_complete_pipeline(
    df=df,
    run_name="experiment_v1",
    feature_engineering_params={
        'create_interactions': True,
        'create_polynomial': True, 
        'select_features': True,
        'max_features': 50
    },
    save_artifacts=True
)

# Analyze results
print(f"Input: {df.shape} → Output: {result_df.shape}")
print(f"Quality Score: {report['data_quality_score']:.3f}")
```

### 3. Experiment Tracking
```python
# View experiments programmatically
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# List experiments
experiments = mlflow.search_experiments()
for exp in experiments:
    print(f"Experiment: {exp.name} (ID: {exp.experiment_id})")

# Compare runs
runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
best_run = runs.loc[runs['metrics.data_quality_score'].idxmax()]
print(f"Best run: {best_run['run_id']} (Score: {best_run['metrics.data_quality_score']})")

# Load best model
model = mlflow.sklearn.load_model(f"runs:/{best_run['run_id']}/best_model")
```

### 4. Model Development Best Practices
```python
# Standard workflow template
def ml_experiment_template():
    """Template for consistent ML experiments."""
    
    # 1. Data validation
    validator = DataValidator()
    validation_report = validator.run_comprehensive_validation(df, 'readmitted', config)
    
    # 2. Preprocessing with consistent transformers
    preprocessor = DataPreprocessor('readmitted')
    preprocessor.fit(df)
    X_processed, y_processed = preprocessor.transform(df, include_target=True)
    
    # 3. Feature engineering
    feature_engineer = FeatureEngineer('readmitted')
    X_engineered, fe_report = feature_engineer.fit_transform(df_preprocessed)
    
    # 4. Model training with MLflow tracking
    with mlflow.start_run():
        model = RandomForestClassifier(**best_params)
        model.fit(X_train, y_train)
        
        # Log everything for reproducibility
        mlflow.log_params(best_params)
        mlflow.log_metrics(evaluation_metrics)
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_artifact("preprocessing_report.json")
```

## 🔧 ML Engineer Workflow

### 1. Large-Scale Hyperparameter Optimization
```bash
# Run comprehensive HPO across multiple algorithms
cd src/training

# Basic HPO run
python3 raytune_hpo.py \
  --data ../../data/diabetic_data.csv \
  --algorithms random_forest gradient_boosting logistic_regression \
  --trials 100 \
  --mlflow-uri http://localhost:5000

# Advanced HPO with custom configuration
python3 -c "
from raytune_hpo import LargeScaleHPO

hpo = LargeScaleHPO('http://localhost:5000', 'Custom_HPO_Experiment')
results = hpo.run_multi_algorithm_hpo(
    X_train, y_train,
    algorithms=['random_forest', 'gradient_boosting', 'svm'],
    trials_per_algorithm=200,
    max_concurrent=8
)

print(f'Best algorithm: {results[\"best_algorithm\"]}')
print(f'Best score: {results[\"best_score\"]:.4f}')
"
```

### 2. Pipeline Orchestration with Airflow
```bash
# Access Airflow UI
# URL: http://localhost:8080
# Credentials: admin/admin

# Trigger main pipeline
curl -X POST "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns" \
     -H "Content-Type: application/json" \
     -u admin:admin \
     -d '{"conf": {"environment": "production"}}'

# Monitor pipeline progress
curl -u admin:admin "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns"

# Check task status
curl -u admin:admin "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns/{dag_run_id}/taskInstances"
```

### 3. Custom Pipeline Configuration
```python
# Using pipeline orchestrator
from pipeline_orchestrator import PipelineOrchestrator

# Create orchestrator
orchestrator = PipelineOrchestrator(
    tracking_uri="http://localhost:5000",
    default_experiment="MediWatch_Custom"
)

# Register custom configuration
custom_config = {
    "data_source": "data/diabetic_data.csv",
    "target_column": "readmitted",
    "experiment_name": "MediWatch_Research",
    "feature_engineering_params": {
        "create_interactions": True,
        "create_polynomial": False,
        "create_domain": True,
        "select_features": True,
        "selection_method": "rfe",
        "max_features": 30
    },
    "tags": {"research_phase": "exploration"}
}

orchestrator.register_pipeline_config("research", custom_config)

# Run pipeline
result = orchestrator.run_pipeline("research", "research_run_1")
print(f"Pipeline completed: {result['data_quality_score']}")
```

## 🌐 DevOps Engineer Workflow

### 1. Infrastructure Management
```bash
# Deploy complete infrastructure
kubectl apply -f k8s/

# Scale API service
kubectl scale deployment mediwatch-api --replicas=5

# Update deployment with new image
kubectl set image deployment/mediwatch-api mediwatch-api=mediwatch:v2.0

# Monitor deployment status
kubectl rollout status deployment/mediwatch-api

# Check resource usage
kubectl top pods
kubectl top nodes
```

### 2. CI/CD Pipeline Management
```bash
# Jenkins Pipeline Operations

# Manual build trigger
curl -X POST "http://localhost:8081/job/mediwatch-cicd/build" \
     --user admin:token

# Remote trigger with parameters
curl -X POST "http://localhost:8081/generic-webhook-trigger/invoke?token=mediwatch-remote-trigger-token" \
     -H "Content-Type: application/json" \
     -d '{
       "trigger_source": "manual",
       "deployment_environment": "production",
       "model_run_id": "latest"
     }'

# Check build status
curl --user admin:token "http://localhost:8081/job/mediwatch-cicd/lastBuild/api/json"
```

### 3. Monitoring & Alerting
```bash
# Run comprehensive monitoring
cd src/monitoring

# Drift detection
python3 drift_detection.py \
  --reference-data ../../data/diabetic_data.csv \
  --current-data ../../data/new_patient_data.csv \
  --preprocessor ../../models/fitted_preprocessor.joblib \
  --output-dir monitoring_reports

# View drift dashboard
open monitoring_reports/drift_dashboard_*.html

# Check monitoring results in MLflow
curl "http://localhost:5000/api/2.0/mlflow/experiments/get-by-name?experiment_name=MediWatch_Monitoring"
```

### 4. Production Deployment Checklist
```bash
# Pre-deployment verification
□ All tests passing
□ Docker image built successfully  
□ Security scan completed
□ Performance benchmarks met
□ Model quality gates passed

# Deployment execution
kubectl apply -f k8s/deployment.yaml
kubectl rollout status deployment/mediwatch-api

# Post-deployment verification
□ Health checks passing
□ API responding correctly
□ Monitoring systems updated
□ Performance metrics within SLA
□ Rollback plan confirmed
```

## 🏥 Healthcare Professional Usage

### 1. Making Predictions via Web Interface
```bash
# Access API documentation
# URL: http://localhost:8000/docs

# Interactive prediction workflow:
# 1. Click "Try it out" on /predict endpoint
# 2. Fill in patient information
# 3. Execute request
# 4. Review prediction results
```

### 2. Understanding Prediction Results
```json
{
  "readmission_probability": 0.73,
  "risk_level": "high", 
  "confidence_score": 0.89,
  "prediction_class": "<30",
  "top_risk_factors": [
    {"feature": "num_medications", "importance": 0.23},
    {"feature": "time_in_hospital", "importance": 0.18},
    {"feature": "number_diagnoses", "importance": 0.15}
  ],
  "model_info": {
    "model_type": "RandomForestClassifier",
    "features_used": 50
  }
}
```

**Interpretation:**
- **readmission_probability**: 73% chance of readmission within 30 days
- **risk_level**: "high" requires immediate attention
- **confidence_score**: Model is 89% confident in this prediction
- **top_risk_factors**: Key factors driving the prediction

### 3. Batch Processing for Multiple Patients
```python
# Batch prediction script
import requests
import pandas as pd
import json

# Load patient data
patients_df = pd.read_csv('patient_batch.csv')

# API endpoint
api_url = "http://localhost:8000/predict"

# Process each patient
results = []
for _, patient in patients_df.iterrows():
    try:
        response = requests.post(api_url, json=patient.to_dict())
        if response.status_code == 200:
            result = response.json()
            results.append({
                'patient_id': patient.get('patient_id', 'unknown'),
                'risk_level': result['risk_level'],
                'probability': result['readmission_probability'],
                'confidence': result['confidence_score']
            })
    except Exception as e:
        print(f"Error processing patient: {e}")

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv('batch_predictions.csv', index=False)
print(f"Processed {len(results)} patients")
```

## 🔍 Monitoring & Maintenance

### 1. System Health Monitoring
```bash
# Quick health check script
#!/bin/bash
echo "🏥 MediWatch System Health Check"
echo "================================"

# Check core services
services=("airflow-webserver:8080" "mlflow-server:5000" "mediwatch-api:8000")
for service in "${services[@]}"; do
    name=$(echo $service | cut -d: -f1)
    port=$(echo $service | cut -d: -f2)
    
    if curl -f -s http://localhost:$port/health > /dev/null; then
        echo "✅ $name (port $port) - Healthy"
    else
        echo "❌ $name (port $port) - Down"
    fi
done

# Check Kubernetes (if deployed)
if kubectl get nodes > /dev/null 2>&1; then
    echo "✅ Kubernetes cluster - Connected"
    echo "📊 Pod status:"
    kubectl get pods -l app=mediwatch-api --no-headers | awk '{print "   " $1 ": " $3}'
else
    echo "⚠️  Kubernetes cluster - Not available"
fi
```

### 2. Performance Monitoring
```bash
# Performance monitoring script
python3 -c "
import requests
import time
import statistics

def test_api_performance(url='http://localhost:8000/predict/example', requests=10):
    response_times = []
    
    for i in range(requests):
        start_time = time.time()
        try:
            response = requests.get(url)
            response_time = (time.time() - start_time) * 1000
            response_times.append(response_time)
            print(f'Request {i+1}: {response_time:.2f}ms')
        except Exception as e:
            print(f'Request {i+1}: FAILED - {e}')
    
    if response_times:
        print(f'\\nPerformance Summary:')
        print(f'Average: {statistics.mean(response_times):.2f}ms')
        print(f'Median: {statistics.median(response_times):.2f}ms')
        print(f'Min: {min(response_times):.2f}ms')
        print(f'Max: {max(response_times):.2f}ms')
    
    return response_times

# Run performance test
test_api_performance()
"
```

### 3. Drift Monitoring Workflow
```bash
# Daily drift monitoring routine
cd src/monitoring

# Run drift detection
python3 drift_detection.py \
  --reference-data ../../data/diabetic_data.csv \
  --current-data ../../data/latest_patient_data.csv \
  --preprocessor ../../models/fitted_preprocessor.joblib \
  --mlflow-uri http://localhost:5000 \
  --output-dir daily_monitoring

# Review results
echo "📊 Drift Detection Results:"
python3 -c "
import json
import glob

# Find latest drift report
reports = glob.glob('daily_monitoring/drift_dashboard_*.html')
if reports:
    latest_report = max(reports)
    print(f'📈 Latest dashboard: {latest_report}')
    
    # Extract key metrics from MLflow
    import mlflow
    mlflow.set_tracking_uri('http://localhost:5000')
    
    runs = mlflow.search_runs(experiment_ids=['MediWatch_Monitoring'])
    if len(runs) > 0:
        latest_run = runs.iloc[0]
        drift_detected = latest_run.get('metrics.overall_drift_detected', 0)
        drift_score = latest_run.get('metrics.drift_score', 0)
        
        print(f'🎯 Drift Status: {\"DETECTED\" if drift_detected else \"NONE\"}')
        print(f'📊 Drift Score: {drift_score:.4f}')
        
        if drift_detected:
            print('🚨 ACTION REQUIRED: Model retraining recommended')
        else:
            print('✅ System operating normally')
"
```

## 🛠️ Operational Procedures

### 1. Routine Maintenance Tasks

#### Daily Tasks
```bash
# 1. Health check
./scripts/health_check.sh

# 2. Review pipeline runs
python3 pipeline_orchestrator.py --summary MediWatch_Production

# 3. Check disk usage
df -h
docker system df

# 4. Backup critical data
./scripts/backup_mlflow.sh
```

#### Weekly Tasks
```bash
# 1. Update Docker images
docker pull apache/airflow:2.6.3
docker pull python:3.9-slim

# 2. Clean up old artifacts
python3 pipeline_orchestrator.py --cleanup 30

# 3. Security updates
docker run --rm -v $(pwd):/app clair-scanner --scan /app

# 4. Performance review
# • Review MLflow experiment metrics
# • Analyze API response times
# • Check resource utilization
```

### 2. Troubleshooting Procedures

#### Pipeline Failures
```bash
# 1. Check Airflow DAG status
curl -u admin:admin "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline"

# 2. Review task logs
# Go to Airflow UI → DAGs → mediwatch_ml_pipeline → Task Instances → Logs

# 3. Check MLflow for error tracking
python3 -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
failed_runs = mlflow.search_runs(filter_string='status = \"FAILED\"')
for _, run in failed_runs.head().iterrows():
    print(f'Failed run: {run[\"run_id\"]} - {run.get(\"params.pipeline_error\", \"Unknown error\")}')
"

# 4. Restart failed tasks
# In Airflow UI: Clear task → Mark success → Re-run
```

#### API Issues
```bash
# 1. Check API health
curl -v http://localhost:8000/health

# 2. Review API logs
docker logs mediwatch-api

# 3. Test model loading
python3 -c "
import sys; sys.path.append('src/api')
from main import load_model_and_preprocessor
try:
    components = load_model_and_preprocessor()
    print('✅ Model components loaded successfully')
    print(f'Model type: {type(components[\"model\"])}')
    print(f'Preprocessor available: {components[\"preprocessor\"] is not None}')
except Exception as e:
    print(f'❌ Model loading failed: {e}')
"

# 4. Reload model
curl -X POST "http://localhost:8000/model/reload"
```

#### Kubernetes Deployment Issues
```bash
# 1. Check pod status
kubectl get pods -l app=mediwatch-api

# 2. Review pod logs
kubectl logs -l app=mediwatch-api --previous

# 3. Check events
kubectl get events --sort-by='.lastTimestamp'

# 4. Debug deployment
kubectl describe deployment mediwatch-api
kubectl describe service mediwatch-api-service

# 5. Test connectivity
kubectl port-forward service/mediwatch-api-service 8080:80
curl http://localhost:8080/health
```

## 📚 Advanced Usage

### 1. Custom Model Integration
```python
# Integrate custom model into pipeline
class CustomHealthcareModel:
    def __init__(self):
        # Your custom model initialization
        pass
    
    def fit(self, X, y):
        # Custom training logic
        pass
    
    def predict(self, X):
        # Custom prediction logic
        pass

# Integration with MLflow
with mlflow.start_run():
    model = CustomHealthcareModel()
    model.fit(X_train, y_train)
    
    # Log custom model
    mlflow.pyfunc.log_model(
        "custom_model",
        python_model=model,
        registered_model_name="MediWatch_Custom"
    )
```

### 2. A/B Testing Setup
```python
# A/B testing configuration
ab_test_config = {
    "model_a": {
        "model_uri": "models:/MediWatch_RandomForest/Production",
        "traffic_percentage": 50
    },
    "model_b": {
        "model_uri": "models:/MediWatch_GradientBoosting/Production", 
        "traffic_percentage": 50
    }
}

# Implement in FastAPI
import random

def select_model_for_prediction():
    if random.random() < 0.5:
        return load_model("model_a")
    else:
        return load_model("model_b")
```

### 3. Multi-Environment Management
```yaml
# Environment-specific configurations

# development.yaml
environment: development
replicas: 1
resources:
  limits:
    cpu: 500m
    memory: 512Mi
mlflow_uri: sqlite:///dev_mlflow.db

# production.yaml  
environment: production
replicas: 5
resources:
  limits:
    cpu: 1000m
    memory: 1Gi
mlflow_uri: postgresql://user:pass@prod-db:5432/mlflow
```

## 🎓 Training & Onboarding

### New User Onboarding Checklist
- [ ] Complete quick start tutorial (30 minutes)
- [ ] Run test prediction workflow
- [ ] Review MLflow experiment tracking
- [ ] Access Airflow pipeline monitoring
- [ ] Test API prediction endpoints
- [ ] Review monitoring dashboards
- [ ] Complete security training (healthcare data)

### Advanced Training Topics
1. **MLflow Advanced Features**: Model registry, model stages, model serving
2. **Airflow Advanced Concepts**: Custom operators, XComs, task groups
3. **Kubernetes Operations**: Scaling, rolling updates, troubleshooting
4. **Monitoring & Alerting**: Custom dashboards, alert configuration
5. **Security Best Practices**: Data privacy, access controls, compliance

## 📞 Support & Resources

### Getting Help
1. **Documentation**: Check SETUP_GUIDE.md and SYSTEM_ARCHITECTURE.md
2. **Logs**: Review component logs for error details
3. **Health Checks**: Use built-in health endpoints
4. **Community**: MLflow, Airflow, FastAPI documentation

### Useful Commands Quick Reference
```bash
# System Status
docker-compose -f docker-compose.airflow.yml ps
kubectl get pods -l app=mediwatch-api

# Service Access
curl http://localhost:8080/health  # Airflow
curl http://localhost:5000/health  # MLflow  
curl http://localhost:8000/health  # API

# Pipeline Operations
python3 pipeline_orchestrator.py --status
python3 test_complete_pipeline.py

# Monitoring
cd src/monitoring && python3 drift_detection.py --help
```

---

**🎯 Remember**: This manual covers the complete MLOps system. Start with the Getting Started section, then explore role-specific workflows based on your responsibilities.

**📈 Success Tip**: Regular monitoring and maintenance are key to successful MLOps operations. Follow the daily/weekly task checklists for optimal system performance.