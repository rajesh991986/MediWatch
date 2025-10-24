import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    validation_name: str
    passed: bool
    message: str
    severity: str = 'INFO'
    details: dict = field(default_factory=dict)
    column: str = None

class DataValidator:
    """Comprehensive data validation utility for healthcare datasets."""
    
    def __init__(self):
        self.validation_results = []
    
    def validate_schema(self, df: pd.DataFrame, expected_schema: Dict[str, str]) -> List[ValidationResult]:
        """Validate DataFrame schema against expected schema."""
        results = []
        
        for column, expected_type in expected_schema.items():
            if column not in df.columns:
                results.append(ValidationResult(
                    validation_name="missing_column",
                    column=column,
                    passed=False,
                    severity="ERROR",
                    message=f"Required column '{column}' is missing",
                    details={"expected_type": expected_type}
                ))
                continue
            
            # Check data type compatibility
            actual_type = str(df[column].dtype)
            
            # Simple type compatibility check
            type_compatible = False
            if expected_type == 'object' and actual_type == 'object':
                type_compatible = True
            elif expected_type in ['int64', 'float64'] and any(t in actual_type for t in ['int', 'float']):
                type_compatible = True
            elif expected_type in actual_type:
                type_compatible = True
            
            if not type_compatible:
                results.append(ValidationResult(
                    validation_name="type_mismatch",
                    column=column,
                    passed=False,
                    severity="WARNING",
                    message=f"Column '{column}' type mismatch: expected {expected_type}, got {actual_type}",
                    details={"expected_type": expected_type, "actual_type": actual_type}
                ))
        
        return results
    
    def validate_missing_values(self, df: pd.DataFrame, max_missing_pct: float = 50.0) -> List[ValidationResult]:
        """Validate missing values in the dataset."""
        results = []
        
        for column in df.columns:
            missing_count = df[column].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            
            if missing_pct > max_missing_pct:
                results.append(ValidationResult(
                    validation_name="excessive_missing_values",
                    column=column,
                    passed=False,
                    severity="ERROR",
                    message=f"Column '{column}' has {missing_pct:.1f}% missing values (threshold: {max_missing_pct}%)",
                    details={"missing_count": missing_count, "missing_percentage": missing_pct}
                ))
            elif missing_pct > 20.0:
                results.append(ValidationResult(
                    validation_name="high_missing_values",
                    column=column,
                    passed=True,
                    severity="WARNING",
                    message=f"Column '{column}' has {missing_pct:.1f}% missing values",
                    details={"missing_count": missing_count, "missing_percentage": missing_pct}
                ))
        
        return results
    
    def validate_value_ranges(self, df: pd.DataFrame, range_rules: Dict[str, Tuple[float, float]]) -> List[ValidationResult]:
        """Validate numerical values are within expected ranges."""
        results = []
        
        for column, (min_val, max_val) in range_rules.items():
            if column not in df.columns:
                continue
            
            # Only validate if column is numeric
            if not pd.api.types.is_numeric_dtype(df[column]):
                continue
            
            # Convert to numeric, coercing errors to NaN
            numeric_column = pd.to_numeric(df[column], errors='coerce')
            
            # Check for values outside the range (excluding NaN)
            valid_mask = ~numeric_column.isna()
            out_of_range_mask = (numeric_column < min_val) | (numeric_column > max_val)
            out_of_range = df[valid_mask & out_of_range_mask]
            
            if len(out_of_range) > 0:
                out_of_range_pct = (len(out_of_range) / len(df)) * 100
                severity = "ERROR" if out_of_range_pct > 5.0 else "WARNING"
                
                results.append(ValidationResult(
                    validation_name="value_range_violation",
                    column=column,
                    passed=out_of_range_pct <= 5.0,
                    severity=severity,
                    message=f"Values outside range [{min_val}, {max_val}]: {len(out_of_range)} records ({out_of_range_pct:.1f}%)",
                    details={
                        "min_allowed": min_val,
                        "max_allowed": max_val,
                        "violations": len(out_of_range),
                        "violation_percentage": out_of_range_pct
                    }
                ))
        
        return results
    
    def validate_categorical_values(self, df: pd.DataFrame, allowed_values: Dict[str, List[str]]) -> List[ValidationResult]:
        """Validate categorical values are within allowed sets."""
        results = []
        
        for column, valid_values in allowed_values.items():
            if column not in df.columns:
                continue
            
            # Skip if column is not categorical
            if df[column].dtype != 'object':
                continue
            
            # Find invalid values
            unique_values = set(df[column].dropna().astype(str).unique())
            valid_values_set = set(str(v) for v in valid_values)
            invalid_values = unique_values - valid_values_set
            
            if invalid_values:
                invalid_count = df[column].astype(str).isin(invalid_values).sum()
                
                results.append(ValidationResult(
                    validation_name="invalid_categorical_values",
                    column=column,
                    passed=False,
                    severity="WARNING",
                    message=f"Invalid categorical values found: {invalid_values}",
                    details={
                        "invalid_values": list(invalid_values),
                        "invalid_count": invalid_count,
                        "valid_values": valid_values
                    }
                ))
        
        return results
    
    def validate_uniqueness(self, df: pd.DataFrame, unique_columns: List[str]) -> List[ValidationResult]:
        """Validate that specified columns have unique values."""
        results = []
        
        for column in unique_columns:
            if column not in df.columns:
                continue
            
            duplicate_count = df[column].duplicated().sum()
            
            if duplicate_count > 0:
                duplicate_pct = (duplicate_count / len(df)) * 100
                
                results.append(ValidationResult(
                    validation_name="duplicate_values",
                    column=column,
                    passed=False,
                    severity="ERROR",
                    message=f"Column '{column}' has {duplicate_count} duplicate values ({duplicate_pct:.1f}%)",
                    details={"duplicate_count": duplicate_count, "duplicate_percentage": duplicate_pct}
                ))
        
        return results
    
    def validate_data_consistency(self, df: pd.DataFrame) -> List[ValidationResult]:
        """Validate data consistency and business logic."""
        results = []
        
        # Check for logical inconsistencies
        if 'age' in df.columns:
            invalid_ages = df[(df['age'] < 0) | (df['age'] > 150)]
            if len(invalid_ages) > 0:
                results.append(ValidationResult(
                    validation_name="invalid_age_values",
                    column="age",
                    passed=False,
                    severity="ERROR",
                    message=f"Invalid age values found: {len(invalid_ages)} records",
                    details={"invalid_ages": invalid_ages['age'].tolist()}
                ))
        
        # Check date formats
        date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        for col in date_columns:
            try:
                pd.to_datetime(df[col], errors='coerce')
            except Exception as e:
                results.append(ValidationResult(
                    validation_name="invalid_date_format",
                    column=col,
                    passed=False,
                    severity="WARNING",
                    message=f"Date column '{col}' has formatting issues: {str(e)}"
                ))
        
        # Healthcare-specific validations
        if 'time_in_hospital' in df.columns:
            invalid_los = df[df['time_in_hospital'] <= 0]
            if len(invalid_los) > 0:
                results.append(ValidationResult(
                    validation_name="invalid_length_of_stay",
                    column="time_in_hospital",
                    passed=False,
                    severity="WARNING",
                    message=f"Invalid length of stay: {len(invalid_los)} records with <= 0 days"
                ))
        
        return results
    
    def validate_target_variable(self, df: pd.DataFrame, target_column: str) -> List[ValidationResult]:
        """Validate target variable properties."""
        results = []
        
        if target_column not in df.columns:
            results.append(ValidationResult(
                validation_name="missing_target",
                column=target_column,
                passed=False,
                severity="ERROR",
                message=f"Target column '{target_column}' not found in dataset"
            ))
            return results
        
        # Check target distribution
        value_counts = df[target_column].value_counts()
        
        if len(value_counts) < 2:
            results.append(ValidationResult(
                validation_name="insufficient_target_classes",
                column=target_column,
                passed=False,
                severity="ERROR",
                message=f"Target variable has only {len(value_counts)} unique value(s)",
                details={"value_counts": value_counts.to_dict()}
            ))
        
        # Check for severe class imbalance
        if len(value_counts) == 2:
            min_class_pct = (value_counts.min() / len(df)) * 100
            if min_class_pct < 5.0:
                results.append(ValidationResult(
                    validation_name="severe_class_imbalance",
                    column=target_column,
                    passed=True,
                    severity="WARNING",
                    message=f"Severe class imbalance: minority class represents {min_class_pct:.1f}% of data",
                    details={"value_counts": value_counts.to_dict(), "minority_class_percentage": min_class_pct}
                ))
        
        return results
    
    def run_comprehensive_validation(self, df: pd.DataFrame, target_column: str, 
                                   validation_config: Dict[str, Any]) -> Dict[str, Any]:
        """Run comprehensive validation suite."""
        logger.info("Starting comprehensive data validation...")
        
        all_results = []
        
        # Schema validation
        if 'expected_schema' in validation_config:
            all_results.extend(self.validate_schema(df, validation_config['expected_schema']))
        
        # Missing values validation
        max_missing_pct = validation_config.get('max_missing_pct', 50.0)
        all_results.extend(self.validate_missing_values(df, max_missing_pct))
        
        # Value ranges validation
        if 'range_rules' in validation_config:
            all_results.extend(self.validate_value_ranges(df, validation_config['range_rules']))
        
        # Categorical values validation
        if 'allowed_values' in validation_config:
            all_results.extend(self.validate_categorical_values(df, validation_config['allowed_values']))
        
        # Uniqueness validation
        if 'unique_columns' in validation_config:
            all_results.extend(self.validate_uniqueness(df, validation_config['unique_columns']))
        
        # Data consistency validation
        all_results.extend(self.validate_data_consistency(df))
        
        # Target variable validation
        all_results.extend(self.validate_target_variable(df, target_column))
        
        # Summarize results
        summary = self._create_validation_summary(all_results)
        
        validation_report = {
            "validation_summary": summary,
            "validation_results": [
                {
                    "validation_name": r.validation_name,
                    "column": getattr(r, 'column', None),
                    "passed": r.passed,
                    "severity": r.severity,
                    "message": r.message,
                    "details": r.details
                }
                for r in all_results
            ],
            "dataset_info": {
                "total_records": len(df),
                "total_columns": len(df.columns),
                "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024
            }
        }
        
        logger.info(f"Validation completed: {summary['total_validations']} checks, "
                   f"{summary['errors']} errors, {summary['warnings']} warnings")
        
        return validation_report
    
    def _create_validation_summary(self, results: List[ValidationResult]) -> Dict[str, Any]:
        """Create summary of validation results."""
        total = len(results)
        errors = sum(1 for r in results if r.severity == 'ERROR')
        warnings = sum(1 for r in results if r.severity == 'WARNING')
        info = sum(1 for r in results if r.severity == 'INFO')
        failed = sum(1 for r in results if not r.passed)
        
        overall_status = "PASSED"
        if errors > 0:
            overall_status = "FAILED"
        elif warnings > 0:
            overall_status = "PASSED_WITH_WARNINGS"
        
        return {
            "overall_status": overall_status,
            "total_validations": total,
            "errors": errors,
            "warnings": warnings,
            "info": info,
            "failed_validations": failed,
            "success_rate": ((total - failed) / total * 100) if total > 0 else 100
        }

def create_validation_config_for_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Create a basic validation configuration for a dataset."""
    config = {
        "max_missing_pct": 80.0,  # Allow up to 80% missing for discovery
    }
    
    # Auto-detect numerical columns and create basic range rules
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    range_rules = {}
    
    for col in numerical_cols:
        # Only apply range rules to truly numeric columns
        if pd.api.types.is_numeric_dtype(df[col]) and not df[col].dtype == 'object':
            if col in ['time_in_hospital']:
                range_rules[col] = (0, 365)
            elif 'id' in col.lower():
                # IDs should be positive
                range_rules[col] = (1, float('inf'))
    
    if range_rules:
        config['range_rules'] = range_rules
    
    return config