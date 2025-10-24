#!/usr/bin/env python3
"""
Large-Scale Hyperparameter Optimization using RayTune
Implements distributed HPO for MediWatch model training
"""

import os
import sys
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, Any, List, Tuple
import logging

# ML Libraries
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LargeScaleHPO:
    """Large-scale hyperparameter optimization with RayTune and MLflow integration."""
    
    def __init__(self, mlflow_tracking_uri: str = None, experiment_name: str = "MediWatch_HPO"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.experiment_name = experiment_name
        self.best_results = {}
        
        # Setup MLflow
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        
        try:
            mlflow.create_experiment(experiment_name)
        except mlflow.exceptions.MlflowException:
            pass  # Experiment already exists
        
        mlflow.set_experiment(experiment_name)
    
    def get_search_spaces(self) -> Dict[str, Dict]:
        """Define comprehensive hyperparameter search spaces."""
        return {
            'random_forest': {
                'n_estimators': [100, 200, 300, 500, 1000],
                'max_depth': [5, 10, 15, 20, 25, None],
                'min_samples_split': [2, 5, 10, 15, 20],
                'min_samples_leaf': [1, 2, 4, 8, 10],
                'max_features': ['sqrt', 'log2', 0.5, 0.7, None],
                'bootstrap': [True, False],
                'criterion': ['gini', 'entropy'],
                'class_weight': ['balanced', None]
            },
            'gradient_boosting': {
                'n_estimators': [100, 200, 300, 500],
                'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                'max_depth': [3, 5, 7, 9, 12],
                'min_samples_split': [2, 5, 10, 15],
                'min_samples_leaf': [1, 2, 4, 8],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'max_features': ['sqrt', 'log2', 0.5, 0.7, None]
            },
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga', 'lbfgs'],
                'max_iter': [1000, 2000, 5000],
                'class_weight': ['balanced', None],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]  # For elasticnet
            },
            'svm': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'kernel': ['rbf', 'poly', 'sigmoid'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0],
                'degree': [2, 3, 4, 5],  # For poly kernel
                'class_weight': ['balanced', None]
            }
        }
    
    def get_model_factory(self) -> Dict[str, Any]:
        """Factory for creating model instances."""
        return {
            'random_forest': lambda **params: RandomForestClassifier(random_state=42, **params),
            'gradient_boosting': lambda **params: GradientBoostingClassifier(random_state=42, **params),
            'logistic_regression': lambda **params: LogisticRegression(random_state=42, **params),
            'svm': lambda **params: SVC(random_state=42, probability=True, **params)
        }
    
    def objective_function(self, config: Dict[str, Any], X_train: pd.DataFrame, 
                          y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, 
                          model_name: str) -> Dict[str, float]:
        """Objective function for hyperparameter optimization."""
        
        # Create model with hyperparameters
        model_factory = self.get_model_factory()
        
        try:
            # Handle special parameter combinations
            if model_name == 'logistic_regression':
                # Handle solver compatibility
                if config.get('penalty') == 'l1' and config.get('solver') not in ['liblinear', 'saga']:
                    config['solver'] = 'liblinear'
                elif config.get('penalty') == 'elasticnet' and config.get('solver') != 'saga':
                    config['solver'] = 'saga'
                elif config.get('penalty') == 'l2' and config.get('solver') == 'liblinear':
                    config['solver'] = 'lbfgs'
                
                # Remove l1_ratio if not using elasticnet
                if config.get('penalty') != 'elasticnet':
                    config.pop('l1_ratio', None)
            
            elif model_name == 'svm':
                # Handle kernel-specific parameters
                if config.get('kernel') != 'poly':
                    config.pop('degree', None)
            
            # Create and train model
            model = model_factory[model_name](**config)
            model.fit(X_train, y_train)
            
            # Predict and calculate metrics
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate comprehensive metrics
            accuracy = accuracy_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)
            
            # AUC (handle binary/multiclass)
            try:
                if y_pred_proba is not None:
                    if len(np.unique(y_val)) == 2:
                        auc = roc_auc_score(y_val, y_pred_proba)
                    else:
                        auc = roc_auc_score(y_val, model.predict_proba(X_val), multi_class='ovr', average='weighted')
                else:
                    auc = 0.0
            except:
                auc = 0.0
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': auc,
                'score': auc  # Primary metric for optimization
            }
            
        except Exception as e:
            logger.warning(f"Model training failed with config {config}: {str(e)}")
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'roc_auc': 0.0,
                'score': 0.0,
                'error': str(e)
            }
    
    def run_raytune_hpo(self, X: pd.DataFrame, y: pd.Series, 
                        model_name: str = 'random_forest',
                        num_samples: int = 100,
                        max_concurrent: int = 4) -> Dict[str, Any]:
        """Run RayTune hyperparameter optimization (if available)."""
        
        if not RAY_AVAILABLE:
            logger.warning("RayTune not available, falling back to grid search")
            return self.run_fallback_hpo(X, y, model_name, num_samples)
        
        try:
            # Initialize Ray
            if not ray.is_initialized():
                ray.init(ignore_reinit_error=True)
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Get search space
            search_spaces = self.get_search_spaces()
            search_space = search_spaces.get(model_name, search_spaces['random_forest'])
            
            # Convert to Ray Tune format
            tune_config = {}
            for param, values in search_space.items():
                if isinstance(values, list):
                    if all(isinstance(v, (int, float)) for v in values if v is not None):
                        tune_config[param] = tune.choice(values)
                    else:
                        tune_config[param] = tune.choice(values)
                else:
                    tune_config[param] = values
            
            # Define trainable function
            def trainable(config):
                metrics = self.objective_function(config, X_train, y_train, X_val, y_val, model_name)
                
                # Log to MLflow within Ray trial
                with mlflow.start_run(nested=True):
                    mlflow.log_params(config)
                    mlflow.log_metrics(metrics)
                    mlflow.set_tags({
                        'model_type': model_name,
                        'optimization_framework': 'raytune',
                        'trial_type': 'hpo_trial'
                    })
                
                # Report metrics to Ray Tune
                tune.report(**metrics)
            
            # Setup scheduler
            scheduler = ASHAScheduler(
                metric="score",
                mode="max",
                max_t=10,
                grace_period=1,
                reduction_factor=2
            )
            
            # Setup reporter
            reporter = CLIReporter(
                metric_columns=["score", "accuracy", "precision", "recall", "f1_score", "training_iteration"]
            )
            
            # Run optimization
            analysis = tune.run(
                trainable,
                config=tune_config,
                num_samples=num_samples,
                scheduler=scheduler,
                progress_reporter=reporter,
                resources_per_trial={"cpu": 1},
                local_dir="/tmp/ray_results",
                name=f"mediwatch_hpo_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                stop={"training_iteration": 1},  # Single iteration per trial for this demo
                max_concurrent_trials=max_concurrent
            )
            
            # Get best result
            best_trial = analysis.best_trial
            best_config = best_trial.config
            best_metrics = best_trial.last_result
            
            # Train final model with best config
            final_model = self.get_model_factory()[model_name](**best_config)
            final_model.fit(X_train, y_train)
            
            # Final evaluation
            final_metrics = self.objective_function(best_config, X_train, y_train, X_val, y_val, model_name)
            
            # Log best model to MLflow
            with mlflow.start_run(run_name=f"raytune_best_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                mlflow.log_params(best_config)
                mlflow.log_metrics(final_metrics)
                mlflow.sklearn.log_model(
                    final_model,
                    f"best_{model_name}_model",
                    registered_model_name=f"MediWatch_Best_{model_name}"
                )
                mlflow.set_tags({
                    'model_type': model_name,
                    'optimization_framework': 'raytune',
                    'is_best_model': True,
                    'total_trials': len(analysis.trials)
                })
            
            return {
                'model_name': model_name,
                'best_config': best_config,
                'best_metrics': final_metrics,
                'total_trials': len(analysis.trials),
                'optimization_time': analysis.total_time,
                'framework': 'raytune'
            }
            
        except Exception as e:
            logger.error(f"RayTune optimization failed: {str(e)}")
            return self.run_fallback_hpo(X, y, model_name, min(num_samples, 20))
        
        finally:
            try:
                ray.shutdown()
            except:
                pass
    
    def run_fallback_hpo(self, X: pd.DataFrame, y: pd.Series, 
                        model_name: str = 'random_forest',
                        num_samples: int = 50) -> Dict[str, Any]:
        """Fallback HPO using sklearn's RandomizedSearchCV."""
        
        from sklearn.model_selection import RandomizedSearchCV
        
        logger.info(f"Running fallback HPO for {model_name} with {num_samples} samples")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Get search space and model
        search_spaces = self.get_search_spaces()
        search_space = search_spaces.get(model_name, search_spaces['random_forest'])
        model_factory = self.get_model_factory()
        
        base_model = model_factory[model_name]()
        
        # Run randomized search
        random_search = RandomizedSearchCV(
            base_model,
            search_space,
            n_iter=num_samples,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            random_state=42,
            verbose=1
        )
        
        # Track all trials in MLflow
        start_time = datetime.now()
        
        with mlflow.start_run(run_name=f"fallback_hpo_{model_name}_{start_time.strftime('%Y%m%d_%H%M%S')}"):
            random_search.fit(X_train, y_train)
            
            # Get best model and results
            best_model = random_search.best_estimator_
            best_config = random_search.best_params_
            
            # Evaluate on validation set
            y_pred = best_model.predict(X_val)
            y_pred_proba = best_model.predict_proba(X_val)[:, 1] if hasattr(best_model, 'predict_proba') else None
            
            final_metrics = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_val, y_pred, average='weighted', zero_division=0),
                'f1_score': f1_score(y_val, y_pred, average='weighted', zero_division=0),
                'roc_auc': roc_auc_score(y_val, y_pred_proba) if y_pred_proba is not None else 0.0,
                'cv_score': random_search.best_score_
            }
            
            # Log to MLflow
            mlflow.log_params(best_config)
            mlflow.log_metrics(final_metrics)
            mlflow.sklearn.log_model(
                best_model,
                f"best_{model_name}_model",
                registered_model_name=f"MediWatch_Fallback_{model_name}"
            )
            mlflow.set_tags({
                'model_type': model_name,
                'optimization_framework': 'sklearn_randomized_search',
                'is_best_model': True,
                'total_trials': num_samples
            })
            
            optimization_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'model_name': model_name,
                'best_config': best_config,
                'best_metrics': final_metrics,
                'total_trials': num_samples,
                'optimization_time': optimization_time,
                'framework': 'sklearn_fallback'
            }
    
    def run_multi_algorithm_hpo(self, X: pd.DataFrame, y: pd.Series, 
                               algorithms: List[str] = None,
                               trials_per_algorithm: int = 50,
                               max_concurrent: int = 2) -> Dict[str, Any]:
        """Run HPO across multiple algorithms and return best overall model."""
        
        if algorithms is None:
            algorithms = ['random_forest', 'gradient_boosting', 'logistic_regression']
        
        logger.info(f"Starting multi-algorithm HPO for: {algorithms}")
        
        results = {}
        best_overall = None
        best_score = 0.0
        
        for algorithm in algorithms:
            logger.info(f"Optimizing {algorithm}...")
            
            if RAY_AVAILABLE:
                result = self.run_raytune_hpo(X, y, algorithm, trials_per_algorithm, max_concurrent)
            else:
                result = self.run_fallback_hpo(X, y, algorithm, trials_per_algorithm)
            
            results[algorithm] = result
            
            # Track best overall model
            current_score = result['best_metrics']['roc_auc']
            if current_score > best_score:
                best_score = current_score
                best_overall = result
        
        # Log comparison results
        with mlflow.start_run(run_name=f"multi_algorithm_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log all algorithm results
            for alg, result in results.items():
                mlflow.log_metrics({
                    f"{alg}_best_auc": result['best_metrics']['roc_auc'],
                    f"{alg}_best_accuracy": result['best_metrics']['accuracy'],
                    f"{alg}_best_f1": result['best_metrics']['f1_score'],
                    f"{alg}_trials": result['total_trials']
                })
            
            # Log best overall
            mlflow.log_params({
                'best_algorithm': best_overall['model_name'],
                'total_algorithms_tested': len(algorithms),
                'total_trials_all_algorithms': sum(r['total_trials'] for r in results.values())
            })
            
            mlflow.log_metrics({
                'best_overall_auc': best_score,
                'algorithm_count': len(algorithms)
            })
            
            mlflow.set_tags({
                'experiment_type': 'multi_algorithm_hpo',
                'algorithms_tested': ','.join(algorithms),
                'optimization_framework': results[algorithms[0]]['framework']
            })
        
        summary = {
            'best_overall_model': best_overall,
            'algorithm_results': results,
            'comparison_summary': {
                alg: {
                    'auc': result['best_metrics']['roc_auc'],
                    'accuracy': result['best_metrics']['accuracy'],
                    'trials': result['total_trials']
                }
                for alg, result in results.items()
            },
            'total_trials': sum(r['total_trials'] for r in results.values()),
            'best_algorithm': best_overall['model_name'],
            'best_score': best_score
        }
        
        logger.info(f"Multi-algorithm HPO completed. Best: {best_overall['model_name']} (AUC: {best_score:.4f})")
        
        return summary
    
    def create_hpo_report(self, hpo_results: Dict[str, Any], output_path: str = None) -> str:
        """Create detailed HPO report."""
        
        report = {
            'hpo_summary': {
                'timestamp': datetime.now().isoformat(),
                'experiment_name': self.experiment_name,
                'best_algorithm': hpo_results['best_algorithm'],
                'best_score': hpo_results['best_score'],
                'total_trials': hpo_results['total_trials'],
                'optimization_framework': hpo_results['best_overall_model']['framework']
            },
            'algorithm_comparison': hpo_results['comparison_summary'],
            'best_model_details': {
                'name': hpo_results['best_overall_model']['model_name'],
                'hyperparameters': hpo_results['best_overall_model']['best_config'],
                'performance_metrics': hpo_results['best_overall_model']['best_metrics'],
                'optimization_time': hpo_results['best_overall_model']['optimization_time']
            },
            'recommendations': self._generate_recommendations(hpo_results)
        }
        
        # Save report
        if output_path is None:
            output_path = f"hpo_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"HPO report saved to: {output_path}")
        return output_path
    
    def _generate_recommendations(self, hpo_results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on HPO results."""
        recommendations = []
        
        best_score = hpo_results['best_score']
        best_model = hpo_results['best_algorithm']
        
        if best_score < 0.6:
            recommendations.append("Model performance is low. Consider feature engineering or data quality improvements.")
        elif best_score < 0.75:
            recommendations.append("Model performance is moderate. Consider ensemble methods or feature selection.")
        else:
            recommendations.append("Model performance is good. Ready for production deployment.")
        
        # Algorithm-specific recommendations
        if best_model == 'random_forest':
            recommendations.append("Random Forest selected. Consider gradient boosting for potentially better performance.")
        elif best_model == 'gradient_boosting':
            recommendations.append("Gradient Boosting selected. Optimal for structured data. Consider XGBoost/LightGBM for large datasets.")
        elif best_model == 'logistic_regression':
            recommendations.append("Logistic Regression selected. Good for interpretability. Consider regularization tuning.")
        
        # Performance recommendations
        performance_scores = [result['auc'] for result in hpo_results['comparison_summary'].values()]
        score_std = np.std(performance_scores)
        
        if score_std < 0.01:
            recommendations.append("Algorithm performance is similar. Feature engineering may have more impact than algorithm choice.")
        else:
            recommendations.append("Significant performance differences between algorithms. Algorithm selection is crucial.")
        
        return recommendations

def run_large_scale_hpo_pipeline(data_path: str, target_column: str = 'readmitted',
                               mlflow_tracking_uri: str = None,
                               algorithms: List[str] = None,
                               trials_per_algorithm: int = 100) -> Dict[str, Any]:
    """Main function to run large-scale HPO pipeline."""
    
    logger.info("Starting Large-Scale HPO Pipeline")
    
    # Load data
    df = pd.read_csv(data_path)
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Encode target if categorical
    if y.dtype == 'object':
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(y)
        logger.info(f"Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    logger.info(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Initialize HPO
    hpo = LargeScaleHPO(mlflow_tracking_uri, "MediWatch_LargeScale_HPO")
    
    # Run multi-algorithm optimization
    results = hpo.run_multi_algorithm_hpo(
        X, y, 
        algorithms=algorithms,
        trials_per_algorithm=trials_per_algorithm
    )
    
    # Generate report
    report_path = hpo.create_hpo_report(results)
    
    logger.info("Large-Scale HPO Pipeline Completed")
    logger.info(f"Best Algorithm: {results['best_algorithm']}")
    logger.info(f"Best Score: {results['best_score']:.4f}")
    logger.info(f"Total Trials: {results['total_trials']}")
    logger.info(f"Report saved to: {report_path}")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MediWatch Large-Scale HPO")
    parser.add_argument("--data", required=True, help="Path to training data CSV")
    parser.add_argument("--target", default="readmitted", help="Target column name")
    parser.add_argument("--mlflow-uri", help="MLflow tracking URI")
    parser.add_argument("--algorithms", nargs="+", default=['random_forest', 'gradient_boosting', 'logistic_regression'], 
                       help="Algorithms to optimize")
    parser.add_argument("--trials", type=int, default=50, help="Trials per algorithm")
    
    args = parser.parse_args()
    
    results = run_large_scale_hpo_pipeline(
        data_path=args.data,
        target_column=args.target,
        mlflow_tracking_uri=args.mlflow_uri,
        algorithms=args.algorithms,
        trials_per_algorithm=args.trials
    )
    
    print(f"HPO completed. Best model: {results['best_algorithm']} (AUC: {results['best_score']:.4f})")