#!/usr/bin/env python3
"""
MediWatch FastAPI - REST API for Patient Readmission Prediction
Production-ready API with comprehensive logging, monitoring, and error handling.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
import os
import logging
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import sys

# Add preprocessing to path
sys.path.append('/opt/airflow/preprocessing')
sys.path.append('/opt/airflow')
sys.path.append('.')

from pydantic import BaseModel, Field, validator
import uvicorn

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API Configuration
API_TITLE = "MediWatch API"
API_DESCRIPTION = """
**MediWatch Patient Readmission Prediction API**

This API provides machine learning-powered predictions for patient readmission risk 
based on comprehensive patient data including demographics, medical history, 
treatments, and hospital stay information.

## Features
- Real-time readmission risk prediction
- Comprehensive input validation
- Detailed prediction confidence scores
- Automatic model loading and caching
- Production monitoring and logging
- Swagger/OpenAPI documentation

## Usage
Send patient data to the `/predict` endpoint to receive readmission risk assessment.
"""
API_VERSION = "1.0.0"

# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model storage
MODEL_CACHE = {}
MLFLOW_MODEL_URI = os.getenv("MLFLOW_MODEL_URI", "models:/MediWatch_Best_random_forest/latest")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")

class PatientData(BaseModel):
    """Patient data schema for prediction requests."""
    
    # Demographics
    race: str = Field(..., description="Patient race", example="Caucasian")
    gender: str = Field(..., description="Patient gender", example="Female")
    age: str = Field(..., description="Age bracket", example="[50-60)")
    
    # Admission details
    admission_type_id: int = Field(..., description="Type of admission", ge=1, le=8, example=1)
    discharge_disposition_id: int = Field(..., description="Discharge disposition", ge=1, le=30, example=1)
    admission_source_id: int = Field(..., description="Admission source", ge=1, le=25, example=7)
    
    # Hospital stay metrics
    time_in_hospital: int = Field(..., description="Days in hospital", ge=1, le=14, example=3)
    num_lab_procedures: int = Field(..., description="Number of lab procedures", ge=0, le=132, example=44)
    num_procedures: int = Field(..., description="Number of procedures", ge=0, le=6, example=1)
    num_medications: int = Field(..., description="Number of medications", ge=1, le=81, example=15)
    
    # Outpatient/Emergency/Inpatient visits
    number_outpatient: int = Field(..., description="Outpatient visits in year before", ge=0, le=42, example=0)
    number_emergency: int = Field(..., description="Emergency visits in year before", ge=0, le=76, example=0)
    number_inpatient: int = Field(..., description="Inpatient visits in year before", ge=0, le=21, example=0)
    
    # Diagnoses
    diag_1: str = Field(..., description="Primary diagnosis", example="250.00")
    diag_2: str = Field(..., description="Secondary diagnosis", example="427.31")
    diag_3: str = Field(..., description="Additional diagnosis", example="414.01")
    number_diagnoses: int = Field(..., description="Number of diagnoses", ge=1, le=16, example=9)
    
    # Lab results
    max_glu_serum: str = Field(..., description="Glucose serum test result", example="None")
    A1Cresult: str = Field(..., description="A1C test result", example="None")
    
    # Medications (sample - full list would be much longer)
    metformin: str = Field(..., description="Metformin medication", example="No")
    repaglinide: str = Field(..., description="Repaglinide medication", example="No")
    nateglinide: str = Field(..., description="Nateglinide medication", example="No")
    chlorpropamide: str = Field(..., description="Chlorpropamide medication", example="No")
    glimepiride: str = Field(..., description="Glimepiride medication", example="No")
    acetohexamide: str = Field(..., description="Acetohexamide medication", example="No")
    glipizide: str = Field(..., description="Glipizide medication", example="No")
    glyburide: str = Field(..., description="Glyburide medication", example="No")
    tolbutamide: str = Field(..., description="Tolbutamide medication", example="No")
    pioglitazone: str = Field(..., description="Pioglitazone medication", example="No")
    rosiglitazone: str = Field(..., description="Rosiglitazone medication", example="No")
    acarbose: str = Field(..., description="Acarbose medication", example="No")
    miglitol: str = Field(..., description="Miglitol medication", example="No")
    troglitazone: str = Field(..., description="Troglitazone medication", example="No")
    tolazamide: str = Field(..., description="Tolazamide medication", example="No")
    examide: str = Field(..., description="Examide medication", example="No")
    citoglipton: str = Field(..., description="Citoglipton medication", example="No")
    insulin: str = Field(..., description="Insulin medication", example="No")
    
    # Combination medications
    glyburide_metformin: str = Field(..., alias="glyburide-metformin", description="Glyburide-metformin", example="No")
    glipizide_metformin: str = Field(..., alias="glipizide-metformin", description="Glipizide-metformin", example="No") 
    glimepiride_pioglitazone: str = Field(..., alias="glimepiride-pioglitazone", description="Glimepiride-pioglitazone", example="No")
    metformin_rosiglitazone: str = Field(..., alias="metformin-rosiglitazone", description="Metformin-rosiglitazone", example="No")
    metformin_pioglitazone: str = Field(..., alias="metformin-pioglitazone", description="Metformin-pioglitazone", example="No")
    
    # Treatment changes
    change: str = Field(..., description="Change in diabetic medications", example="No")
    diabetesMed: str = Field(..., description="Diabetic medication prescribed", example="Yes")

    @validator('*')
    def validate_not_empty(cls, v):
        if isinstance(v, str) and v.strip() == '':
            raise ValueError('Field cannot be empty')
        return v

    class Config:
        allow_population_by_field_name = True

class PredictionResponse(BaseModel):
    """Response schema for prediction requests."""
    
    readmission_probability: float = Field(..., description="Probability of readmission", ge=0.0, le=1.0)
    risk_level: str = Field(..., description="Risk level category", example="medium")
    confidence_score: float = Field(..., description="Model confidence", ge=0.0, le=1.0)
    prediction_class: str = Field(..., description="Predicted class", example="<30")
    
    # Additional insights
    top_risk_factors: List[Dict[str, float]] = Field(..., description="Top factors contributing to risk")
    model_info: Dict[str, str] = Field(..., description="Model metadata")
    prediction_metadata: Dict[str, Any] = Field(..., description="Prediction metadata")

class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str
    timestamp: str
    model_loaded: bool
    api_version: str

def load_model_and_preprocessor():
    """Load the latest model and preprocessing components."""
    global MODEL_CACHE
    
    try:
        # Setup MLflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
        # Load model
        if 'model' not in MODEL_CACHE:
            try:
                model = mlflow.sklearn.load_model(MLFLOW_MODEL_URI)
                MODEL_CACHE['model'] = model
                logger.info(f"Loaded model from MLflow: {MLFLOW_MODEL_URI}")
            except Exception as e:
                logger.warning(f"Could not load from model registry: {e}")
                # Fallback to local model if available
                model_path = Path("models/best_model.joblib")
                if model_path.exists():
                    MODEL_CACHE['model'] = joblib.load(model_path)
                    logger.info("Loaded model from local file")
                else:
                    raise HTTPException(status_code=500, detail="No model available")
        
        # Load preprocessor
        if 'preprocessor' not in MODEL_CACHE:
            try:
                from preprocessing import DataPreprocessor
                preprocessor_path = Path("models/fitted_preprocessor.joblib")
                if preprocessor_path.exists():
                    preprocessor = DataPreprocessor()
                    preprocessor.load_preprocessor(str(preprocessor_path))
                    MODEL_CACHE['preprocessor'] = preprocessor
                    logger.info("Loaded preprocessor from local file")
                else:
                    logger.warning("No preprocessor found - using raw features")
                    MODEL_CACHE['preprocessor'] = None
            except Exception as e:
                logger.warning(f"Could not load preprocessor: {e}")
                MODEL_CACHE['preprocessor'] = None
        
        return MODEL_CACHE
        
    except Exception as e:
        logger.error(f"Failed to load model components: {e}")
        raise HTTPException(status_code=500, detail=f"Model loading failed: {str(e)}")

def get_model_dependencies() -> Dict[str, Any]:
    """Dependency injection for model components."""
    return load_model_and_preprocessor()

def calculate_risk_level(probability: float) -> str:
    """Convert probability to risk level."""
    if probability < 0.3:
        return "low"
    elif probability < 0.7:
        return "medium"
    else:
        return "high"

def get_feature_importance(model, feature_names: List[str], top_k: int = 5) -> List[Dict[str, float]]:
    """Get top feature importances from the model."""
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_)
        else:
            return []
        
        # Get top k features
        indices = np.argsort(importances)[-top_k:][::-1]
        
        return [
            {
                "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
                "importance": float(importances[i])
            }
            for i in indices
        ]
        
    except Exception as e:
        logger.warning(f"Could not extract feature importances: {e}")
        return []

@app.get("/", response_class=JSONResponse)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "MediWatch Patient Readmission Prediction API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        model_cache = load_model_and_preprocessor()
        model_loaded = 'model' in model_cache and model_cache['model'] is not None
        
        return HealthResponse(
            status="healthy" if model_loaded else "degraded",
            timestamp=datetime.now().isoformat(),
            model_loaded=model_loaded,
            api_version=API_VERSION
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now().isoformat(),
            model_loaded=False,
            api_version=API_VERSION
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict_readmission(
    patient_data: PatientData,
    background_tasks: BackgroundTasks,
    dependencies: Dict[str, Any] = Depends(get_model_dependencies)
) -> PredictionResponse:
    """
    Predict patient readmission risk.
    
    **Input**: Complete patient information including demographics, medical history, 
    current treatments, and hospital stay details.
    
    **Output**: Readmission probability, risk level, confidence score, and explanatory factors.
    """
    
    prediction_start_time = datetime.now()
    
    try:
        # Get model and preprocessor
        model = dependencies['model']
        preprocessor = dependencies.get('preprocessor')
        
        if model is None:
            raise HTTPException(status_code=500, detail="Model not available")
        
        # Convert Pydantic model to DataFrame
        patient_dict = patient_data.dict(by_alias=True)
        df = pd.DataFrame([patient_dict])
        
        # Apply preprocessing if available
        if preprocessor is not None:
            try:
                X_processed, _ = preprocessor.transform(df, include_target=False)
                feature_names = preprocessor.get_feature_names()
                df_processed = pd.DataFrame(X_processed, columns=feature_names)
            except Exception as e:
                logger.warning(f"Preprocessing failed, using raw features: {e}")
                df_processed = df.select_dtypes(include=[np.number])
                feature_names = df_processed.columns.tolist()
        else:
            # Use numeric features only if no preprocessor
            df_processed = df.select_dtypes(include=[np.number])
            feature_names = df_processed.columns.tolist()
        
        # Make prediction
        try:
            # Get prediction probabilities
            if hasattr(model, 'predict_proba'):
                prediction_proba = model.predict_proba(df_processed)[0]
                prediction_class_idx = np.argmax(prediction_proba)
                max_probability = prediction_proba[prediction_class_idx]
                
                # Handle different target encodings
                if hasattr(model, 'classes_'):
                    prediction_class = str(model.classes_[prediction_class_idx])
                else:
                    prediction_class = str(prediction_class_idx)
            else:
                # Fallback for models without probability
                prediction_class_idx = model.predict(df_processed)[0]
                max_probability = 0.8  # Assume high confidence
                prediction_class = str(prediction_class_idx)
            
            # Calculate confidence score (based on probability margin)
            if hasattr(model, 'predict_proba') and len(prediction_proba) > 1:
                sorted_proba = np.sort(prediction_proba)[::-1]
                confidence_score = (sorted_proba[0] - sorted_proba[1]) if len(sorted_proba) > 1 else sorted_proba[0]
            else:
                confidence_score = max_probability
            
            # Determine risk level
            risk_level = calculate_risk_level(max_probability)
            
            # Get feature importance
            top_risk_factors = get_feature_importance(model, feature_names, top_k=5)
            
            # Log prediction for monitoring
            prediction_log = {
                'timestamp': prediction_start_time.isoformat(),
                'prediction_class': prediction_class,
                'probability': float(max_probability),
                'confidence': float(confidence_score),
                'risk_level': risk_level,
                'model_uri': MLFLOW_MODEL_URI,
                'preprocessing_applied': preprocessor is not None,
                'feature_count': len(feature_names)
            }
            
            # Add to background logging
            background_tasks.add_task(log_prediction_to_mlflow, prediction_log)
            
            # Prepare response
            response = PredictionResponse(
                readmission_probability=float(max_probability),
                risk_level=risk_level,
                confidence_score=float(confidence_score),
                prediction_class=prediction_class,
                top_risk_factors=top_risk_factors,
                model_info={
                    "model_uri": MLFLOW_MODEL_URI,
                    "model_type": type(model).__name__,
                    "features_used": len(feature_names)
                },
                prediction_metadata={
                    "prediction_id": f"pred_{prediction_start_time.strftime('%Y%m%d_%H%M%S_%f')}",
                    "timestamp": prediction_start_time.isoformat(),
                    "processing_time_ms": (datetime.now() - prediction_start_time).total_seconds() * 1000,
                    "api_version": API_VERSION
                }
            )
            
            logger.info(f"Prediction completed: {prediction_class} ({max_probability:.3f})")
            return response
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
        
    except Exception as e:
        logger.error(f"Request processing failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid request: {str(e)}")

async def log_prediction_to_mlflow(prediction_log: Dict[str, Any]):
    """Background task to log predictions to MLflow for monitoring."""
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        
        with mlflow.start_run(run_name=f"api_prediction_{prediction_log['timestamp']}"):
            mlflow.log_params({
                'model_uri': prediction_log['model_uri'],
                'api_version': API_VERSION,
                'preprocessing_applied': prediction_log['preprocessing_applied']
            })
            
            mlflow.log_metrics({
                'prediction_probability': prediction_log['probability'],
                'confidence_score': prediction_log['confidence'],
                'feature_count': prediction_log['feature_count']
            })
            
            mlflow.set_tags({
                'source': 'api_prediction',
                'prediction_class': prediction_log['prediction_class'],
                'risk_level': prediction_log['risk_level']
            })
        
    except Exception as e:
        logger.warning(f"Failed to log prediction to MLflow: {e}")

@app.get("/model/info")
async def get_model_info(dependencies: Dict[str, Any] = Depends(get_model_dependencies)):
    """Get information about the currently loaded model."""
    try:
        model = dependencies['model']
        preprocessor = dependencies.get('preprocessor')
        
        model_info = {
            "model_type": type(model).__name__ if model else "None",
            "model_uri": MLFLOW_MODEL_URI,
            "has_preprocessor": preprocessor is not None,
            "mlflow_tracking_uri": MLFLOW_TRACKING_URI,
            "feature_count": len(preprocessor.get_feature_names()) if preprocessor else "unknown",
            "model_loaded_at": datetime.now().isoformat()
        }
        
        # Get model parameters if available
        if hasattr(model, 'get_params'):
            model_info["model_parameters"] = model.get_params()
        
        return model_info
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@app.post("/model/reload")
async def reload_model():
    """Reload the model from MLflow (useful for model updates)."""
    global MODEL_CACHE
    
    try:
        # Clear cache
        MODEL_CACHE.clear()
        
        # Reload model
        load_model_and_preprocessor()
        
        return {
            "status": "success",
            "message": "Model reloaded successfully",
            "timestamp": datetime.now().isoformat(),
            "model_uri": MLFLOW_MODEL_URI
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model reload failed: {str(e)}")

@app.get("/predict/example")
async def get_prediction_example():
    """Get an example prediction request for API testing."""
    example_patient = {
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
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "diag_1": "250.00",
        "diag_2": "427.31", 
        "diag_3": "414.01",
        "number_diagnoses": 9,
        "max_glu_serum": "None",
        "A1Cresult": "None",
        "metformin": "No",
        "repaglinide": "No",
        "nateglinide": "No",
        "chlorpropamide": "No",
        "glimepiride": "No",
        "acetohexamide": "No",
        "glipizide": "No",
        "glyburide": "No",
        "tolbutamide": "No",
        "pioglitazone": "No",
        "rosiglitazone": "No",
        "acarbose": "No",
        "miglitol": "No",
        "troglitazone": "No",
        "tolazamide": "No",
        "examide": "No",
        "citoglipton": "No",
        "insulin": "No",
        "glyburide-metformin": "No",
        "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No",
        "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No",
        "change": "No",
        "diabetesMed": "Yes"
    }
    
    return {
        "example_request": example_patient,
        "usage": "POST /predict with this JSON payload",
        "note": "Modify values as needed for different scenarios"
    }

# Custom OpenAPI schema
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        routes=app.routes,
    )
    
    # Add custom information
    openapi_schema["info"]["contact"] = {
        "name": "MediWatch Team",
        "email": "support@mediwatch.com"
    }
    
    openapi_schema["info"]["license"] = {
        "name": "MIT License"
    }
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

if __name__ == "__main__":
    # Load model at startup
    try:
        load_model_and_preprocessor()
        logger.info("Model and preprocessor loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model at startup: {e}")
    
    # Run server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )