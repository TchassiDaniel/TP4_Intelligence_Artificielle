"""
==============================================================================
Exercise 2: Conv3D for 3D Volumetric Data Classification
==============================================================================
This script orchestrates the training of a 3D Convolutional Neural Network
for a volumetric data classification task.

It performs the following steps:
1.  Defines all hyperparameters directly in the script.
2.  Initializes an MLflow run for experiment tracking using `src.tracking`.
3.  Generates a synthetic dataset of 3D volumetric "scans" with classification
    labels using `src.data_simulation`.
4.  Builds a configurable 3D CNN model using `src.models`.
5.  Compiles and trains the model on the synthetic data.
6.  Logs all parameters, metrics, and model artifacts to MLflow.
"""

import mlflow
import mlflow.tensorflow
from sklearn.model_selection import train_test_split
from tensorflow import keras

from src.data_simulation import generate_synthetic_volumetric_data
from src.models import build_conv3d_classifier
from src.tracking import init_mlflow_run

def run_conv3d_exercise():
    """Main function to run the Conv3D training exercise."""
    # 1. Define Hyperparameters
    print("Defining hyperparameters for the Conv3D exercise...")
    params = {
        # Data parameters
        "num_samples": 200,
        "test_size": 0.2,
        "depth": 32,
        "height": 32,
        "width": 32,
        "seed": 42,
        # Model architecture parameters
        "input_shape": [32, 32, 32, 1],
        "num_classes": 1,
        "filters": [16, 32, 64],
        "kernel_size": [3, 3, 3],
        "pool_size": [2, 2, 2],
        "dense_units": 128,
        "dropout": 0.5,
        # Training parameters
        "epochs": 10,
        "batch_size": 8,
        "optimizer": "adam",
        "learning_rate": 0.0001,
        "loss_function": "binary_crossentropy"
    }

    # 2. Initialize MLflow Run
    init_mlflow_run(
        experiment_name="TP4_Exercise2_Conv3D_Classification",
        run_name="Conv3D_Hardcoded_Params"
    )
    mlflow.log_params(params)

    # 3. Generate Data
    print("Generating synthetic 3D volumetric data...")
    X, Y = generate_synthetic_volumetric_data(
        num_samples=params['num_samples'],
        depth=params['depth'],
        height=params['height'],
        width=params['width']
    )
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=params['test_size'], random_state=params['seed']
    )
    print(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
    mlflow.log_param("train_samples", len(X_train))
    mlflow.log_param("test_samples", len(X_test))

    # 4. Build Model
    print("Building 3D CNN model...")
    model = build_conv3d_classifier(
        input_shape=tuple(params['input_shape']),
        num_classes=params['num_classes'],
        filters=params['filters'],
        kernel_size=params['kernel_size'],
        pool_size=params['pool_size'],
        dense_units=params['dense_units'],
        dropout=params['dropout']
    )
    model.summary()

    # 5. Compile Model
    print("Compiling model...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']),
        loss=params['loss_function'],
        metrics=['accuracy']
    )

    # 6. Train Model
    print("\n" + "="*50)
    print("Starting Conv3D Training...")
    print("="*50)
    history = model.fit(
        X_train, Y_train,
        batch_size=params['batch_size'],
        epochs=params['epochs'],
        validation_split=0.2, # Use a portion of training data for validation
        callbacks=[
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss')
        ],
        verbose=1
    )

    # 7. Log results and evaluate
    print("\nTraining finished. Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, Y_test, verbose=0)
    test_metrics = {'test_loss': test_loss, 'test_accuracy': test_accuracy}
    mlflow.log_metrics(test_metrics)
    print(f"Test Set Evaluation: {test_metrics}")

    # Log model artifact
    mlflow.tensorflow.log_model(model, "conv3d-model")

    print("\nConv3D exercise complete. Check MLflow for results.")
    mlflow.end_run()

if __name__ == '__main__':
    run_conv3d_exercise()