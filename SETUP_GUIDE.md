# MediWatch MLOps Platform - Complete Setup Guide

## 🏥 Overview
MediWatch is a comprehensive MLOps platform for predicting patient readmission using machine learning. This guide provides step-by-step instructions to set up and run the complete system.

## 📋 Table of Contents
1. [Prerequisites](#prerequisites)
2. [Quick Start with Docker Compose](#quick-start)
3. [Individual Component Setup](#individual-components)
4. [Production Deployment](#production-deployment)
5. [Usage Examples](#usage-examples)
6. [Troubleshooting](#troubleshooting)

## 🛠️ Prerequisites

### System Requirements
- **OS**: Linux/macOS/Windows with WSL2
- **Memory**: Minimum 8GB RAM (16GB recommended)
- **Storage**: 20GB free space
- **CPU**: 4+ cores recommended

### Required Software
```bash
# 1. Docker and Docker Compose
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
sudo curl -L "https://github.com/docker/compose/releases/download/v2.20.0/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# 2. Kubernetes (kubectl)
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl

# 3. Python 3.7+ with pip
sudo apt update && sudo apt install python3 python3-pip
```

### Data Preparation
1. **Download Dataset**:
   ```bash
   # Download diabetes dataset from Kaggle
   mkdir -p data
   # Place diabetic_data.csv in data/ directory
   ```

2. **Verify Data Structure**:
   ```bash
   head -n 5 data/diabetic_data.csv
   # Should show patient records with readmission data
   ```

## 🚀 Quick Start with Docker Compose

### Step 1: Start Core Services
```bash
# 1. Set required environment variables
export AIRFLOW_UID=$(id -u)
export AIRFLOW_PROJ_DIR=$(pwd)

# 2. Start Airflow and MLflow services
docker-compose -f docker-compose.airflow.yml up -d

# 3. Wait for services to be ready (2-3 minutes)
docker-compose -f docker-compose.airflow.yml logs -f
```

### Step 2: Access Web Interfaces
- **Airflow UI**: http://localhost:8080 (admin/admin)
- **MLflow UI**: http://localhost:5000
- **API Documentation**: http://localhost:8000/docs (after API deployment)

### Step 3: Run Initial Pipeline
```bash
# Trigger the main ML pipeline
curl -X POST "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns" \
     -H "Content-Type: application/json" \
     -u admin:admin \
     -d '{}'
```

## 🔧 Individual Component Setup

### 1. MLflow Experiment Tracking
```bash
# Install dependencies
pip3 install mlflow scikit-learn pandas numpy joblib

# Test preprocessing pipeline
python3 test_complete_pipeline.py

# Expected Output:
# ✅ Basic Functionality: PASSED
# ✅ Artifact Logging: PASSED  
# ✅ Pipeline Parameters: PASSED
```

### 2. Large-Scale Hyperparameter Optimization
```bash
# Install RayTune (optional - has fallback to sklearn)
pip3 install "ray[tune]" optuna hyperopt

# Run HPO pipeline
cd src/training
python3 raytune_hpo.py --data ../../data/diabetic_data.csv --trials 50

# Expected Output:
# HPO completed. Best model: random_forest (AUC: 0.8234)
```

### 3. FastAPI Inference Service
```bash
# Install FastAPI dependencies
pip3 install fastapi uvicorn pydantic

# Start API server
cd src/api
python3 main.py

# Test API health
curl http://localhost:8000/health

# Get example request format
curl http://localhost:8000/predict/example

# Expected Output:
# {"status": "healthy", "model_loaded": true}
```

### 4. Model Monitoring with Evidently
```bash
# Install Evidently
pip3 install evidently

# Run drift detection
cd src/monitoring
python3 drift_detection.py \
  --reference-data ../../data/diabetic_data.csv \
  --current-data ../../data/diabetic_data.csv \
  --mlflow-uri http://localhost:5000

# Expected Output:
# 📊 Drift Status: no_drift
# ⚠️  Severity: low
# 📈 Dashboard: monitoring_reports/drift_dashboard_*.html
```

### 5. Docker Containerization
```bash
# Build MediWatch API image
docker build -t mediwatch:latest .

# Run containerized API
docker run -d -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  --name mediwatch-api \
  mediwatch:latest

# Test containerized API
curl http://localhost:8000/health

# Expected Output:
# Container running successfully on port 8000
```

### 6. Kubernetes Deployment
```bash
# Start local Kubernetes cluster (minikube)
minikube start --cpus=4 --memory=8192

# Deploy MediWatch services
kubectl apply -f k8s/

# Check deployment status
kubectl get pods -l app=mediwatch-api

# Get service URL
minikube service mediwatch-api-service --url

# Expected Output:
# http://192.168.49.2:30080 (example URL)
```

## 🏭 Production Deployment

### Complete System Architecture
```bash
# 1. Start all services with Docker Compose
export AIRFLOW_UID=$(id -u)
export AIRFLOW_PROJ_DIR=$(pwd)

docker-compose -f docker-compose.airflow.yml up -d

# 2. Wait for initialization (check logs)
docker-compose -f docker-compose.airflow.yml logs airflow-init

# 3. Verify services are running
docker-compose -f docker-compose.airflow.yml ps

# Expected Services:
# ✅ airflow-webserver (port 8080)
# ✅ airflow-scheduler  
# ✅ airflow-worker
# ✅ postgres (database)
# ✅ mlflow-server (port 5000)
```

### Jenkins CI/CD Setup
```bash
# 1. Start Jenkins (separate Docker container)
docker run -d -p 8081:8080 -p 50000:50000 \
  -v jenkins_home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  --name jenkins-mediwatch \
  jenkins/jenkins:lts

# 2. Get initial admin password
docker logs jenkins-mediwatch | grep -A 5 -B 5 "initialAdminPassword"

# 3. Access Jenkins UI: http://localhost:8081
# 4. Install required plugins:
#    - Docker Pipeline
#    - Kubernetes CLI
#    - Generic Webhook Trigger
#    - Email Extension

# 5. Configure Jenkins job:
#    - Create new Pipeline job
#    - Point to jenkins/Jenkinsfile
#    - Configure webhook token: mediwatch-remote-trigger-token
```

## 📊 Usage Examples

### 1. Run Complete MLOps Pipeline
```bash
# Method 1: Via Airflow UI
# 1. Go to http://localhost:8080
# 2. Find "mediwatch_ml_pipeline" DAG
# 3. Click "Trigger DAG"

# Method 2: Via API
curl -X POST "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns" \
     -H "Content-Type: application/json" \
     -u admin:admin \
     -d '{"conf": {"environment": "production"}}'

# Method 3: Via Python orchestrator
python3 pipeline_orchestrator.py --config production
```

### 2. Individual Component Usage

#### Run Preprocessing Pipeline
```bash
python3 -c "
from preprocessing import create_mlflow_pipeline
import pandas as pd

# Load data
df = pd.read_csv('data/diabetic_data.csv')

# Run pipeline
pipeline = create_mlflow_pipeline('MediWatch_Test')
result_df, report = pipeline.run_complete_pipeline(df, save_artifacts=True)

print(f'Pipeline completed: {df.shape} → {result_df.shape}')
print(f'Quality Score: {report[\"data_quality_score\"]:.3f}')
"
```

#### Run Hyperparameter Optimization
```bash
cd src/training
python3 raytune_hpo.py \
  --data ../../data/diabetic_data.csv \
  --algorithms random_forest gradient_boosting logistic_regression \
  --trials 100 \
  --mlflow-uri http://localhost:5000
```

#### Test API Inference
```bash
# Get example request format
curl -X GET "http://localhost:8000/predict/example"

# Make prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "race": "Caucasian",
       "gender": "Female", 
       "age": "[50-60)",
       "admission_type_id": 1,
       "discharge_disposition_id": 1,
       "admission_source_id": 7,
       "time_in_hospital": 3,
       "num_lab_procedures": 44,
       "num_procedures": 1,
       "num_medications": 15,
       ...
     }'
```

#### Run Drift Detection
```bash
cd src/monitoring
python3 drift_detection.py \
  --reference-data ../../data/diabetic_data.csv \
  --current-data ../../data/diabetic_data.csv \
  --preprocessor ../../models/fitted_preprocessor.joblib \
  --mlflow-uri http://localhost:5000
```

### 3. Remote Pipeline Triggering

#### Trigger Jenkins from Airflow
```python
# In Airflow DAG task
import requests

jenkins_url = "http://jenkins:8080"
trigger_url = f"{jenkins_url}/generic-webhook-trigger/invoke?token=mediwatch-remote-trigger-token"

payload = {
    "trigger_source": "airflow",
    "triggered_by": "drift_detection_dag",
    "deployment_environment": "production",
    "model_run_id": "latest"
}

response = requests.post(trigger_url, json=payload)
print(f"Jenkins triggered: {response.status_code}")
```

#### Trigger Airflow from External System
```bash
# Trigger main ML pipeline
curl -X POST "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns" \
     -H "Content-Type: application/json" \
     -u admin:admin \
     -d '{"conf": {"triggered_by": "external_system"}}'
```

## 🏗️ Component Architecture

### System Overview
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Source   │───▶│   Airflow       │───▶│   MLflow       │
│   (diabetic_    │    │   Orchestrator  │    │   Tracking     │
│    data.csv)    │    │   (Port 8080)   │    │   (Port 5000)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                 │                       ▲
                                 ▼                       │
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Jenkins       │◀───│   RayTune HPO   │───▶│   Model         │
│   CI/CD         │    │   Distributed   │    │   Registry      │
│   (Port 8081)   │    │   Training      │    │   Storage       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Kubernetes    │◀───│   FastAPI       │───▶│   Evidently     │
│   Deployment    │    │   Inference     │    │   Monitoring    │
│   (Scalable)    │    │   (Port 8000)   │    │   Dashboard     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Data Flow
1. **Data Ingestion**: Airflow loads and validates data
2. **Preprocessing**: MLflow-tracked data transformation
3. **HPO**: RayTune optimizes models across algorithms  
4. **Model Selection**: Best model stored in MLflow registry
5. **Deployment**: Jenkins builds and deploys to Kubernetes
6. **Inference**: FastAPI serves predictions with monitoring
7. **Monitoring**: Evidently detects drift and triggers retraining

## 🔍 Verification Steps

### 1. Verify Core Services
```bash
# Check Docker services
docker-compose -f docker-compose.airflow.yml ps

# Expected output:
# SERVICE               STATUS
# postgres             Up (healthy)
# airflow-webserver    Up (healthy)  
# airflow-scheduler    Up (healthy)
# mlflow-server        Up

# Check web interfaces
curl -f http://localhost:8080/health  # Airflow
curl -f http://localhost:5000/health  # MLflow
```

### 2. Verify Pipeline Components
```bash
# Test preprocessing
python3 -c "import preprocessing; print('✅ Preprocessing OK')"

# Test MLflow integration
python3 test_complete_pipeline.py

# Test API (if running)
curl http://localhost:8000/health
```

### 3. Verify MLOps Workflow
```bash
# 1. Trigger complete pipeline via Airflow
curl -X POST "http://localhost:8080/api/v1/dags/mediwatch_ml_pipeline/dagRuns" \
     -u admin:admin -H "Content-Type: application/json" -d '{}'

# 2. Monitor in Airflow UI: http://localhost:8080
# 3. Check MLflow experiments: http://localhost:5000
# 4. Verify model artifacts and metrics
```

## 📱 Web Interface Screenshots

### Airflow Dashboard
```
🔗 URL: http://localhost:8080
👤 Username: admin
🔑 Password: admin

Expected View:
├── DAGs List
│   └── mediwatch_ml_pipeline ✅ Active
├── Task Instances
│   ├── data_ingestion ✅ Success
│   ├── preprocessing ✅ Success
│   ├── hyperparameter_optimization ✅ Success
│   ├── drift_detection ✅ Success
│   └── deployment_decision ✅ Success
└── Logs and Monitoring
```

### MLflow Experiment Tracking
```
🔗 URL: http://localhost:5000

Expected Experiments:
├── MediWatch_Production_Airflow
│   ├── Runs: 15+ successful runs
│   ├── Models: Registered models
│   └── Artifacts: 8 categories logged
├── MediWatch_LargeScale_HPO  
│   ├── Algorithm Comparisons
│   └── Best Model Selection
└── MediWatch_Monitoring
    ├── Drift Detection Results
    └── Performance Tracking
```

### FastAPI Swagger Documentation
```
🔗 URL: http://localhost:8000/docs

Interactive API Documentation:
├── 🏠 GET  /              # API Information
├── 💗 GET  /health        # Health Check
├── 🎯 POST /predict       # Main Prediction Endpoint
├── 📊 GET  /model/info    # Model Information  
├── 🔄 POST /model/reload  # Reload Model
└── 📝 GET  /predict/example # Example Request
```

## ⚡ Performance Benchmarks

### Expected Performance Metrics
- **API Response Time**: <200ms for single prediction
- **Pipeline Completion**: 10-15 minutes for full workflow
- **HPO Training**: 50-100 trials in 20-30 minutes  
- **Docker Build**: 3-5 minutes
- **Kubernetes Deployment**: 2-3 minutes rollout

### System Resource Usage
```bash
# Monitor system resources
docker stats

# Expected usage:
# CONTAINER              CPU %    MEM USAGE / LIMIT
# airflow-webserver     5-10%    512MB / 1GB
# airflow-scheduler     2-5%     256MB / 512MB  
# mlflow-server         1-3%     128MB / 256MB
# postgres              1-2%     64MB / 128MB
```

## 🔧 Configuration Options

### MLflow Configuration
```bash
# Environment variables for MLflow
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_DEFAULT_ARTIFACT_ROOT=./mlruns

# Backend store (for production)
export BACKEND_STORE_URI=postgresql://user:pass@db:5432/mlflow
```

### Airflow Configuration
```bash
# Set Airflow home
export AIRFLOW_HOME=$(pwd)/airflow

# Configure connections (in Airflow UI)
# - mlflow_default: http://mlflow-server:5000
# - postgres_default: postgres://airflow:airflow@postgres:5432/airflow
```

### API Configuration
```bash
# Environment variables for FastAPI
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_MODEL_URI=models:/MediWatch_Best_random_forest/latest
export API_ENV=production
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Airflow Services Won't Start
```bash
# Check permissions
ls -la logs/ dags/ plugins/
sudo chown -R $USER:$USER logs/ dags/ plugins/

# Reset Airflow database
docker-compose -f docker-compose.airflow.yml down -v
docker-compose -f docker-compose.airflow.yml up -d
```

#### 2. MLflow Connection Issues
```bash
# Test MLflow connectivity
curl -f http://localhost:5000/api/2.0/mlflow/experiments/list

# Check MLflow logs
docker-compose -f docker-compose.airflow.yml logs mlflow-server
```

#### 3. API Won't Start
```bash
# Check for port conflicts
lsof -i :8000

# Test API dependencies
cd src/api
python3 -c "import fastapi, uvicorn, pydantic; print('✅ API deps OK')"

# Check model loading
python3 -c "
import sys; sys.path.append('../../')
from src.api.main import load_model_and_preprocessor
try:
    load_model_and_preprocessor()
    print('✅ Model loading OK')
except Exception as e:
    print(f'❌ Model loading failed: {e}')
"
```

#### 4. Docker Build Failures
```bash
# Clean Docker system
docker system prune -a -f

# Build with verbose output
docker build -t mediwatch:debug --progress=plain .

# Check intermediate layers
docker images --filter="dangling=true"
```

#### 5. Kubernetes Deployment Issues
```bash
# Check cluster status
kubectl cluster-info

# Check pod logs
kubectl logs -l app=mediwatch-api

# Debug deployment
kubectl describe deployment mediwatch-api
kubectl describe service mediwatch-api-service

# Check resource usage
kubectl top nodes
kubectl top pods
```

### Performance Troubleshooting

#### Memory Issues
```bash
# Check system memory
free -h

# Adjust Docker Compose limits
# Edit docker-compose.airflow.yml and reduce memory limits

# Monitor container memory
docker stats --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}"
```

#### Slow Pipeline Execution
```bash
# Check Airflow task parallelism
# Edit airflow.cfg: max_active_runs_per_dag = 1

# Monitor MLflow experiment duration
python3 -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
runs = mlflow.search_runs()
print('Recent run durations:')
for _, run in runs.head().iterrows():
    duration = run['end_time'] - run['start_time'] if run['end_time'] else 'Running'
    print(f'  {run[\"tags.mlflow.runName\"]}: {duration}')
"
```

## 🎯 Success Indicators

### ✅ Successful Setup Checklist
- [ ] All Docker services running (5/5 containers)
- [ ] Airflow UI accessible (http://localhost:8080)
- [ ] MLflow UI accessible (http://localhost:5000)
- [ ] Main DAG visible in Airflow
- [ ] Test pipeline run completes successfully
- [ ] MLflow experiments contain tracked runs
- [ ] FastAPI documentation accessible
- [ ] Docker image builds successfully
- [ ] Kubernetes manifests apply without errors

### 📈 Performance Indicators
- [ ] Pipeline completes in <15 minutes
- [ ] API responds in <200ms
- [ ] HPO finds models with AUC >0.75
- [ ] Drift detection runs without errors
- [ ] All tests pass (test_complete_pipeline.py)

### 🔍 Quality Indicators  
- [ ] MLflow tracks 18+ metrics per run
- [ ] 8+ artifact categories logged
- [ ] Comprehensive API documentation
- [ ] Docker image <2GB size
- [ ] Zero critical security vulnerabilities

## 🆘 Emergency Procedures

### Quick System Reset
```bash
# Stop all services
docker-compose -f docker-compose.airflow.yml down -v
docker system prune -a -f

# Remove all data (CAUTION: Deletes all experiments)
rm -rf logs/* mlruns/*

# Restart from scratch
export AIRFLOW_UID=$(id -u)
docker-compose -f docker-compose.airflow.yml up -d
```

### Emergency Model Deployment
```bash
# Force deployment via Jenkins (skipping quality gates)
curl -X POST "http://localhost:8081/generic-webhook-trigger/invoke?token=mediwatch-remote-trigger-token" \
     -H "Content-Type: application/json" \
     -d '{
       "trigger_source": "emergency",
       "deployment_environment": "production",
       "force_deploy": true
     }'
```

## 🎓 Next Steps After Setup

1. **Data Integration**: Connect to real patient data sources
2. **Security Hardening**: Configure authentication and HTTPS
3. **Production Scaling**: Set up multi-node Kubernetes cluster
4. **Monitoring Enhancement**: Add Prometheus/Grafana metrics
5. **CI/CD Enhancement**: Add automated testing and staging environments

---

**💡 Pro Tip**: Start with the Quick Start method to get familiar with the system, then explore individual components for deeper understanding.

**📞 Support**: For issues not covered in this guide, check the logs in each component and verify network connectivity between services.