#!/usr/bin/env python3
"""
Comprehensive test script for MediWatch MLflow integrated preprocessing pipeline.
Tests experiment tracking, artifact logging, and pipeline functionality.
"""

import pandas as pd
import numpy as np
import os
import sys
import tempfile
import shutil
from pathlib import Path

# Add preprocessing to path
sys.path.append('.')

from preprocessing import MLflowIntegratedPipeline, create_mlflow_pipeline
import mlflow

def setup_test_environment():
    """Setup a temporary MLflow tracking directory."""
    temp_dir = tempfile.mkdtemp(prefix='mlflow_test_')
    tracking_uri = f"file://{temp_dir}"
    print(f"Created temporary MLflow tracking directory: {temp_dir}")
    return temp_dir, tracking_uri

def create_sample_diabetes_data():
    """Create sample diabetes-like data for testing."""
    np.random.seed(42)
    n_samples = 500
    
    data = {
        'race': np.random.choice(['Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian'], n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'age': np.random.randint(18, 90, n_samples),  # Numeric ages instead of categorical
        'admission_type_id': np.random.randint(1, 9, n_samples),
        'discharge_disposition_id': np.random.randint(1, 30, n_samples),
        'admission_source_id': np.random.randint(1, 26, n_samples),
        'time_in_hospital': np.random.randint(1, 15, n_samples),
        'num_lab_procedures': np.random.randint(0, 133, n_samples),
        'num_procedures': np.random.randint(0, 7, n_samples),
        'num_medications': np.random.randint(1, 82, n_samples),
        'number_outpatient': np.random.randint(0, 43, n_samples),
        'number_emergency': np.random.randint(0, 77, n_samples),
        'number_inpatient': np.random.randint(0, 22, n_samples),
        'diag_1': np.random.choice(['250.00', '401.9', '427.31', '414.01', '272.4'], n_samples),
        'diag_2': np.random.choice(['250.00', '401.9', '427.31', '414.01', '272.4', '?'], n_samples),
        'diag_3': np.random.choice(['250.00', '401.9', '427.31', '414.01', '272.4', '?'], n_samples),
        'number_diagnoses': np.random.randint(1, 17, n_samples),
        'max_glu_serum': np.random.choice(['None', 'Norm', '>200', '>300'], n_samples),
        'A1Cresult': np.random.choice(['None', 'Norm', '>7', '>8'], n_samples),
        'metformin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'repaglinide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'nateglinide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'chlorpropamide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glimepiride': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'acetohexamide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glipizide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glyburide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'tolbutamide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'pioglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'rosiglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'acarbose': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'miglitol': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'troglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'tolazamide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'examide': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'citoglipton': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'insulin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glyburide-metformin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glipizide-metformin': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'glimepiride-pioglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'metformin-rosiglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'metformin-pioglitazone': np.random.choice(['No', 'Steady', 'Up', 'Down'], n_samples),
        'change': np.random.choice(['No', 'Ch'], n_samples),
        'diabetesMed': np.random.choice(['Yes', 'No'], n_samples),
        'readmitted': np.random.choice(['<30', '>30', 'NO'], n_samples)
    }
    
    # Add some missing values to make it realistic
    df = pd.DataFrame(data)
    
    # Introduce missing values
    missing_cols = ['diag_2', 'diag_3', 'max_glu_serum', 'A1Cresult']
    for col in missing_cols:
        mask = np.random.random(len(df)) < 0.1  # 10% missing
        df.loc[mask, col] = np.nan
    
    return df

def test_basic_functionality():
    """Test basic MLflow integration functionality."""
    print("\n=== Testing Basic Functionality ===")
    
    temp_dir, tracking_uri = setup_test_environment()
    
    try:
        # Create sample data
        df = create_sample_diabetes_data()
        print(f"Created sample dataset with shape: {df.shape}")
        
        # Create MLflow integrated pipeline
        pipeline = create_mlflow_pipeline(
            experiment_name="MediWatch_Test_Basic",
            tracking_uri=tracking_uri,
            target_column='readmitted'
        )
        
        print("Created MLflow integrated pipeline")
        
        # Run basic pipeline test
        result_df, report = pipeline.run_complete_pipeline(
            df=df,
            run_name="basic_functionality_test",
            save_artifacts=True,
            tags={"test_type": "basic_functionality"}
        )
        
        print(f"Pipeline completed successfully!")
        print(f"Input shape: {df.shape}")
        print(f"Output shape: {result_df.shape}")
        print(f"Data quality score: {report['data_quality_score']:.3f}")
        
        # Verify MLflow artifacts were created
        experiments = mlflow.search_experiments()
        print(f"Found {len(experiments)} MLflow experiment(s)")
        
        runs = mlflow.search_runs(experiment_ids=[experiments[0].experiment_id])
        print(f"Found {len(runs)} MLflow run(s)")
        
        if len(runs) > 0:
            print(f"Latest run status: {runs.iloc[0]['status']}")
            metrics_regex = r'^metrics\.'
            print(f"Latest run metrics: {dict(runs.iloc[0].filter(regex=metrics_regex).dropna())}")
        
        return True
        
    except Exception as e:
        print(f"Basic functionality test failed: {str(e)}")
        return False
    
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_artifact_logging():
    """Test MLflow artifact logging capabilities."""
    print("\n=== Testing Artifact Logging ===")
    
    temp_dir, tracking_uri = setup_test_environment()
    
    try:
        # Create sample data
        df = create_sample_diabetes_data()
        
        # Create MLflow integrated pipeline
        pipeline = create_mlflow_pipeline(
            experiment_name="MediWatch_Test_Artifacts",
            tracking_uri=tracking_uri,
            target_column='readmitted'
        )
        
        # Run pipeline with artifact logging
        result_df, report = pipeline.run_complete_pipeline(
            df=df,
            run_name="artifact_logging_test",
            save_artifacts=True,
            feature_engineering_params={
                'create_interactions': True,
                'create_polynomial': True,
                'create_domain': True,
                'create_statistical': True,
                'select_features': True,
                'selection_method': 'chi2',
                'max_features': 30
            },
            tags={"test_type": "artifact_logging"}
        )
        
        # Verify artifacts
        runs = mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name("MediWatch_Test_Artifacts").experiment_id])
        
        if len(runs) > 0:
            run_id = runs.iloc[0]['run_id']
            client = mlflow.tracking.MlflowClient()
            artifacts = client.list_artifacts(run_id)
            
            print(f"Found {len(artifacts)} artifact directories:")
            for artifact in artifacts:
                print(f"  - {artifact.path}")
                
                # List files in each directory
                sub_artifacts = client.list_artifacts(run_id, artifact.path)
                for sub_artifact in sub_artifacts:
                    print(f"    - {sub_artifact.path}")
        
        return True
        
    except Exception as e:
        print(f"Artifact logging test failed: {str(e)}")
        return False
    
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_pipeline_parameters():
    """Test different pipeline parameter configurations."""
    print("\n=== Testing Pipeline Parameters ===")
    
    temp_dir, tracking_uri = setup_test_environment()
    
    try:
        # Create sample data
        df = create_sample_diabetes_data()
        
        # Test different configurations
        configs = [
            {
                'name': 'minimal_features',
                'params': {
                    'create_interactions': False,
                    'create_polynomial': False,
                    'create_domain': True,
                    'create_statistical': False,
                    'select_features': True,
                    'max_features': 20
                }
            },
            {
                'name': 'full_features',
                'params': {
                    'create_interactions': True,
                    'create_polynomial': True,
                    'create_domain': True,
                    'create_statistical': True,
                    'select_features': True,
                    'max_features': 50
                }
            }
        ]
        
        pipeline = create_mlflow_pipeline(
            experiment_name="MediWatch_Test_Parameters",
            tracking_uri=tracking_uri,
            target_column='readmitted'
        )
        
        results = {}
        for config in configs:
            print(f"Testing configuration: {config['name']}")
            
            result_df, report = pipeline.run_complete_pipeline(
                df=df,
                run_name=f"param_test_{config['name']}",
                feature_engineering_params=config['params'],
                save_artifacts=False,
                tags={"test_type": "parameter_testing", "config": config['name']}
            )
            
            results[config['name']] = {
                'input_shape': df.shape,
                'output_shape': result_df.shape,
                'data_quality_score': report['data_quality_score'],
                'feature_engineering_report': report['feature_engineering_report']
            }
        
        # Compare results
        print("\nConfiguration Comparison:")
        for name, result in results.items():
            print(f"{name}:")
            print(f"  Input -> Output: {result['input_shape']} -> {result['output_shape']}")
            print(f"  Quality Score: {result['data_quality_score']:.3f}")
            print(f"  Features Created: {result['feature_engineering_report']['total_features_after_engineering']}")
            print(f"  Final Features: {result['feature_engineering_report']['final_selected_features']}")
        
        return True
        
    except Exception as e:
        print(f"Pipeline parameters test failed: {str(e)}")
        return False
    
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_error_handling():
    """Test pipeline error handling."""
    print("\n=== Testing Error Handling ===")
    
    temp_dir, tracking_uri = setup_test_environment()
    
    try:
        # Create problematic data
        df_bad = pd.DataFrame({
            'col1': [1, 2, 3],
            'col2': ['a', 'b', 'c'],
            'wrong_target': ['x', 'y', 'z']
        })
        
        pipeline = create_mlflow_pipeline(
            experiment_name="MediWatch_Test_Errors",
            tracking_uri=tracking_uri,
            target_column='readmitted'  # This column doesn't exist
        )
        
        try:
            result_df, report = pipeline.run_complete_pipeline(
                df=df_bad,
                run_name="error_handling_test",
                save_artifacts=False
            )
            print("ERROR: Pipeline should have failed but didn't!")
            return False
        except Exception as e:
            print(f"Pipeline correctly failed with error: {str(e)}")
            
            # Check if error was logged to MLflow
            runs = mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name("MediWatch_Test_Errors").experiment_id])
            if len(runs) > 0:
                params_regex = r'^params\.'
                run_params = runs.iloc[0].filter(regex=params_regex).dropna()
                if 'params.pipeline_error' in run_params.index:
                    print("Error was properly logged to MLflow")
                else:
                    print("Warning: Error was not logged to MLflow")
            
            return True
        
    except Exception as e:
        print(f"Error handling test failed unexpectedly: {str(e)}")
        return False
    
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    """Run all tests."""
    print("Starting MLflow Integration Tests for MediWatch Pipeline")
    print("=" * 60)
    
    tests = [
        ("Basic Functionality", test_basic_functionality),
        ("Artifact Logging", test_artifact_logging),
        ("Pipeline Parameters", test_pipeline_parameters),
        ("Error Handling", test_error_handling)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\nRunning test: {test_name}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"Test {test_name} failed with exception: {str(e)}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(tests)
    
    for test_name, success in results.items():
        status = "PASSED" if success else "FAILED"
        print(f"{test_name}: {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! MLflow integration is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())