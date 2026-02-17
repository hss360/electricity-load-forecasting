import numpy as np
import pandas as pd
import os
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import json
import mlflow

def main():

    current_path = Path.cwd()
    parent_path = current_path.parent
    features_dir = parent_path / "src" / "data" / "processed" / "features"
    scaler_dir = parent_path / "src" /"models"/"scaler.pkl"
    model_dir =  parent_path / "src" /"models"/"nn_demand_forecaster.keras"
    

    X_path = features_dir / "X_test.parquet"
    y_path = features_dir / "y_test.parquet"

    X_test = pd.read_parquet(X_path)
    y_test = pd.read_parquet(y_path)

    X_test = X_test.to_numpy(np.float32)
    y_test = y_test.to_numpy(np.float32)

    scaler = joblib.load(scaler_dir)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    model = keras.models.load_model(model_dir)

    y_predictions = model.predict(X_test_scaled)
    y_actual = y_test

    n_horizons = y_actual.shape[1]
    horizon_minutes = [(i + 1) * 15 for i in range(n_horizons)]

    print("\nMAE per forecast horizon:")
    for h, mins in enumerate(horizon_minutes):
        mae_h = mean_absolute_error(y_actual[:, h], y_predictions[:, h])
        print(f"+{mins:>3} min ({mins//60}h {mins%60}m): MAE = {mae_h:.4f}")

    # Overall metrics (flatten to 1D)
    y_predictions_arr = y_predictions.flatten()
    y_actual_arr = y_actual.flatten()

    mae = mean_absolute_error(y_actual_arr, y_predictions_arr)
    mse = mean_squared_error(y_actual_arr, y_predictions_arr)
    r2 = r2_score(y_actual_arr, y_predictions_arr)

    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R-squared (R2) Score: {r2:.4f}")

    # Log everything to MLflow
    run_id_path = parent_path / "src" / "models" / "run_id.txt"
    with open(run_id_path, "r") as f:
        run_id = f.read().strip()

    mlflow.set_experiment("electricity-demand-forecast")

    with mlflow.start_run(run_id=run_id):
        #You're just saying "hey MLflow, open up that same run from training,
        # I want to add some more numbers to it." That's it. It's purely for record keeping
        # — so when you look at the MLflow UI, you see training metrics AND test metrics together on one page.
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_mse", mse)
        mlflow.log_metric("test_r2", r2)

        for h, mins in enumerate(horizon_minutes):
            mae_h = mean_absolute_error(y_actual[:, h], y_predictions[:, h])
            mlflow.log_metric("horizon_mae", mae_h, step=mins)


    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R-squared (R2) Score: {r2:.4f}")

#The issue is how does evaluate_model.py know which run to log to?

#Think about it — when you run evaluate_model.py as a separate script, it has no idea what happened in training_model.py. It's a completely separate Python process. If you just do mlflow.start_run() in evaluate without specifying a run ID, MLflow creates a brand new run — so your test metrics end up on a different run from your training metrics.
#By saving the run ID to a file, you're creating a handshake between the two scripts:

#training_model.py trains → logs training metrics → saves run_id.txt
#evaluate_model.py reads run_id.txt → opens that same run → logs test metrics to it

#Thats why we track the id

if __name__=='__main__':
    main()