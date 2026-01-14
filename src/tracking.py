"""
This module provides utility functions for MLflow experiment tracking.
"""
import mlflow
import os
from dotenv import load_dotenv

def init_mlflow_run(experiment_name: str, run_name: str):
    """
    Initializes and starts an MLflow run with a specified name.

    It configures the MLflow tracking URI from environment variables.

    Args:
        experiment_name (str): The name for the MLflow experiment.
        run_name (str): The name for the specific run within the experiment.

    Returns:
        mlflow.ActiveRun: The context manager for the active MLflow run.
    """
    load_dotenv() # Load environment variables from .env file
    
    # It is good practice to set the tracking URI from an environment variable
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    
    mlflow.set_experiment(experiment_name)
    
    # Start the MLflow run
    run = mlflow.start_run(run_name=run_name)
    
    print(f"MLflow run '{run.info.run_name}' started in experiment '{experiment_name}'.")
    
    return run