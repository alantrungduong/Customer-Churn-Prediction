"""
Docstring for model_pipeline.src.scripts.train
"""
from pathlib import Path
import argparse
import pandas as pd
import yaml
from loguru import logger

from sklearn.preprocessing import LabelEncoder

from src.mlflow_utils.experiment_tracker import ExperimentTracker
from src.model.xgboost_trainer import GenericBinaryClassifierTrainer
from src.utility.helper import load_config
import os

# Use setdefault so Docker/Airflow env vars take priority over these fallbacks
os.environ.setdefault("AWS_ACCESS_KEY_ID", "minio")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minio123")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")




def main():
    parser = argparse.ArgumentParser(description="Train a churn classifier (model type from config)")
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file",
    )

    parser.add_argument(
        "--training-data-path",
        type=str,
        default="data/training_data.csv",
        help="Path to training data",
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="MLflow run name",
    )
  
    args = parser.parse_args()

    logger.info("Loading configuration...")
    config = load_config(args.config)

    if args.experiment_name:
        config["mlflow"]["experiment_name"] = args.experiment_name
    logger.info(f"Experiment name: {args.experiment_name}")

    # Allow MLFLOW_TRACKING_URI env var to override config (e.g. inside Docker)
    if os.environ.get("MLFLOW_TRACKING_URI"):
        config["mlflow"]["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    
    logger.info("Initializing MLflow experiment tracker...")
    tracker = ExperimentTracker(
        tracking_uri=config["mlflow"]["tracking_uri"],
        experiment_name=config["mlflow"]["experiment_name"],
        artifact_location=config["mlflow"].get("artifact_location"),
    )

    logger.info(f"Loading training data from {args.training_data_path=}")
    data_path = Path(args.training_data_path)

    if data_path.suffix.lower() == '.csv':
        data = pd.read_csv(data_path)
    elif data_path.suffix.lower() in ['.parquet', '.pq']:
        data = pd.read_parquet(data_path)
    else:
        supported_formats = [".csv", ".parquet", ".pq"]
        raise ValueError(
            f"Unsupported file format: {data_path.suffix}. "
            f"Supported formats are: {supported_formats}"
        )
    logger.info(f"Loaded {len(data)} samples with {len(data.columns)} features")

    target_col = config["features"]["target_column"]
    feature_cols = config["features"]["training_features"]

    # Feature preprocessing (one-hot encoding of categorical columns) is NOT
    # done here any more: the trainer fits it on the training split only and
    # stores it inside the logged sklearn Pipeline, so validation/test rows
    # never influence the encoders and serving receives raw feature values.
    #
    # Only a non-numeric *target* is label-encoded. This uses the label
    # vocabulary only (no feature statistics), so encoding before the split
    # does not leak information; the encoder is stored with the model to
    # decode predicted labels.
    target_encoder = None
    if not pd.api.types.is_numeric_dtype(data[target_col]):
        target_encoder = LabelEncoder()
        data[target_col] = target_encoder.fit_transform(data[target_col].astype(str))
        logger.info(f"Label-encoded target classes: {list(target_encoder.classes_)}")

    trainer = GenericBinaryClassifierTrainer(
        config=config["model"],
        experiment_tracker=tracker,
        model_type=config['model']['model_type']
    )

    tags: dict = config["mlflow"]["tags"]
    with tracker.start_run(
        run_name=args.run_name,
        tags=tags,
    ) as run:
        logger.info(f"Started MLflow run: {run.info.run_id}")

        # 64 / 16 / 20 by default: validation drives early stopping and model
        # selection; test is used only for the final reported metrics.
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(
            data=data,
            target_col=target_col,
            feature_cols=feature_cols,
            test_size=config["model"]["train_test_split"],
            val_size=config["model"].get("validation_split", 0.2),
            random_state=config["model"]["random_state"],
        )
        tracker.log_params({"n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test)})

        trainer.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            params=config["model"]["parameters"],
            X_test=X_test,
            y_test=y_test,
        )

        trainer.save_model(
            model_name=config['model']['name'],
            input_example=data[feature_cols].head(5),
            label_encoder=target_encoder,
        )

        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"Run Name: {args.run_name or 'N/A'}")
        

if __name__ == "__main__":
    main()