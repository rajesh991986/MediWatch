-- Initialize databases for MLflow and Airflow
CREATE DATABASE IF NOT EXISTS mlflow;
CREATE DATABASE IF NOT EXISTS airflow;

-- Create users and grant permissions
CREATE USER IF NOT EXISTS mlflow_user WITH PASSWORD 'mlflow_password';
CREATE USER IF NOT EXISTS airflow_user WITH PASSWORD 'airflow_password';

-- Grant permissions to mlflow database
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlflow_user;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO postgres;

-- Grant permissions to airflow database  
GRANT ALL PRIVILEGES ON DATABASE airflow TO airflow_user;
GRANT ALL PRIVILEGES ON DATABASE airflow TO postgres;

-- Switch to airflow database and grant schema permissions
\c airflow;
GRANT ALL ON SCHEMA public TO airflow_user;
GRANT ALL ON SCHEMA public TO postgres;

-- Switch to mlflow database and grant schema permissions
\c mlflow;
GRANT ALL ON SCHEMA public TO mlflow_user;
GRANT ALL ON SCHEMA public TO postgres;