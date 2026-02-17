import numpy as np
import pandas as pd
import mlflow
import joblib
import os
from pathlib import Path

def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    #Connect to the MLflow database. Same as every other script.
    model = mlflow.keras.load_model("models:/electricity-demand-forecaster/2")
    #load the model from registry by name - no hardcoded paths
    #since we are using the second model uploaded - same name thus version2 - load model number 2

    client = mlflow.tracking.MlflowClient()
    #Creates a client object that lets you do more advanced MLflow operations things
    #  like looking up model version details, downloading specific artifacts
    #  Think of it as a direct line to the MLflow backend.
    mv = client.get_model_version("electricity-demand-forecaster","2")
    #Look up the details for electricity-demand-forecaster version 1."
    # This returns a model version object that contains metadata including which run it came from
    run_id = mv.run_id
    artifacts = client.list_artifacts(run_id)
    for a in artifacts:
        print(a.path)
    scaler_path = client.download_artifacts(run_id,"scaler.pkl")
    #Go to that run, find the artifact called scaler.pkl, download it to a temporary local folder,
    # and give me the path
    scaler = joblib.load(scaler_path)
    #Load the scaler from that downloaded file.

#so basically search for this model version:  ("electricity-demand-forecaster","1")
# Then get the run id of this, and from the run_id only then we can get the scaler.pkl

#Because the model and scaler are both stored under the same run, but only the model got registered with a name. The scaler is just a loose artifact sitting in that run's artifact folder.
# So the chain is:
#Model name → gives you the model version
#Model version → gives you the run ID
#Run ID → gives you access to the scaler artifact
    

    current_path = Path.cwd()
    parent_path = current_path.parent
    features_dir = parent_path / "src" / "data" / "processed" / "features"
    X_test = pd.read_parquet(features_dir / "X_test.parquet")

    sample = X_test.head(5).to_numpy(np.float32)
    sample_scaled = scaler.transform(sample)

    predictions = model.predict(sample_scaled)
    print("Prediction for next 5 time steps:")
    print(predictions)

if __name__ == "__main__":
    main()