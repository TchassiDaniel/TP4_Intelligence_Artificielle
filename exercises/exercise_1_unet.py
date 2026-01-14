"""
==============================================================================
Exercise 1: U-Net for 2D Medical Image Segmentation
==============================================================================
This script orchestrates the training of a 2D U-Net model for semantic
segmentation, following modern MLOps practices.

It performs the following steps:
1.  Defines all hyperparameters directly in the script.
2.  Initializes an MLflow run for experiment tracking using `src.tracking`.
3.  Generates a synthetic dataset of 2D medical images and masks using
    `src.data_simulation`.
4.  Builds a programmatic U-Net model using `src.models`.
5.  Compiles the model with custom segmentation metrics from `src.metrics`.
6.  Trains the model on the synthetic data.
7.  Logs all parameters, metrics, and model artifacts to MLflow.
"""

import mlflow
import mlflow.tensorflow
from sklearn.model_selection import train_test_split
from tensorflow import keras

from src.data_simulation import generate_synthetic_medical_data
from src.models import build_unet
from src.metrics import dice_coeff, iou_metric, dice_loss
from src.tracking import init_mlflow_run

def get_loss_function(name: str):
    """Returns a loss function based on its name."""
    if name == "dice_loss":
        return dice_loss
    elif name == "binary_crossentropy":
        return keras.losses.binary_crossentropy
    elif name == "combined_bce_dice":
        def combined_loss(y_true, y_pred):
            bce = keras.losses.binary_crossentropy(y_true, y_pred)
            return bce + dice_loss(y_true, y_pred)
        return combined_loss
    else:
        raise ValueError(f"Unknown loss function: {name}")

def run_unet_exercise():
    """Main function to run the U-Net training exercise."""
    # 1. Define Hyperparameters
    print("Defining hyperparameters for the U-Net exercise...")
    params = {
        # Data parameters
        "num_samples": 500,
        "test_size": 0.3,
        "val_size": 0.5,
        "img_size": 128,
        "seed": 42,
        # Model architecture parameters
        "input_shape": [128, 128, 1],
        "num_classes": 1,
        "encoder_filters": [32, 64, 128, 256],
        "bridge_filters": 512,
        # Training parameters
        "epochs": 15,
        "batch_size": 16,
        "optimizer": "adam",
        "learning_rate": 0.0001,
        "loss_function": "combined_bce_dice"
    }

    # 2. Initialize MLflow Run
    init_mlflow_run(
        experiment_name="TP4_Exercise1_UNet_Segmentation",
        run_name="UNet_Hardcoded_Params"
    )
    mlflow.log_params(params)

    # 3. Generate Data
    print("Generating synthetic 2D medical data...")
    X, Y = generate_synthetic_medical_data(
        num_samples=params['num_samples'],
        img_size=params['img_size']
    )
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y, test_size=params['test_size'], random_state=params['seed']
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=params['val_size'], random_state=params['seed']
    )
    print(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    mlflow.log_param("train_samples", len(X_train))
    mlflow.log_param("val_samples", len(X_val))
    mlflow.log_param("test_samples", len(X_test))

    # 4. Build Model
    print("Building U-Net model...")
    model = build_unet(
        input_shape=tuple(params['input_shape']),
        num_classes=params['num_classes'],
        encoder_filters=params['encoder_filters'],
        bridge_filters=params['bridge_filters']
    )
    model.summary()

    # 5. Compile Model
    print("Compiling model...")
    loss_function = get_loss_function(params['loss_function'])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']),
        loss=loss_function,
        metrics=[dice_coeff, iou_metric, 'binary_accuracy']
    )

    # 6. Train Model
    print("\n" + "="*50)
    print("Starting U-Net Training...")
    print("="*50)
    history = model.fit(
        X_train, Y_train,
        batch_size=params['batch_size'],
        epochs=params['epochs'],
        validation_data=(X_val, Y_val),
        callbacks=[
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
            keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, monitor='val_loss')
        ],
        verbose=1
    )

    # 7. Log results and evaluate
    print("\nTraining finished. Evaluating on test set...")
    test_results = model.evaluate(X_test, Y_test, verbose=0)
    test_metrics = {
        'test_loss': test_results[0],
        'test_dice_coeff': test_results[1],
        'test_iou_metric': test_results[2],
        'test_accuracy': test_results[3]
    }
    mlflow.log_metrics(test_metrics)
    print(f"Test Set Evaluation: {test_metrics}")
    
    # Log model artifact
    mlflow.tensorflow.log_model(model, "unet-model")
    
    print("\nU-Net exercise complete. Check MLflow for results.")
    mlflow.end_run()

if __name__ == '__main__':
    run_unet_exercise()