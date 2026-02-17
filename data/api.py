from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import mlflow
import joblib
from pathlib import Path

current_path = Path.cwd()
parent_path = current_path.parent
models_dir = parent_path / "src" / "models"
#setting up the paths and the model directories

mlflow.set_tracking_uri("sqlite:///mlflow.db")
#connects to your MLflow database so we can look up registered models
client = mlflow.tracking.MlflowClient()

model_name = "electricity-demand-forecaster"
#model = mlflow.keras.load_model("models:/electricity-demand-forecaster/")
mv = client.get_latest_versions(model_name)[0]

scaler_path = client.download_artifacts(mv.run_id, "scaler.pkl")
#getting the path where scaler.pkl lives of that run_id
#also Downloading scaler.pkl from the artifact store of that run_id and returning the
# local filesystem path where it now lives. (its a temp folder but its saved in the variable scaler_path)
scaler = joblib.load(scaler_path)
#from this scaler path we load in the scaler

app = FastAPI(title="Electricity Demand Forecaster")

class PredictionRequest(BaseModel):
    features: list[float]
#Defines what the request body must look like. Anyone calling /predict must
#  send JSON with a features field containing a list of numbers. If they send
#  a string or miss the field, FastAPI automatically returns a 422 error with 
# a clear message. They don't get through to your model with bad data.

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request:PredictionRequest):
    #app.post("/predict") means "when someone sends a POST request to /predict, run this function
    features = np.array(request.features).reshape(1, -1)
    #Takes the list of floats from the request and converts it to a 2D numpy array. reshape(1, -1) 
    #makes it one row with however many columns — the shape the model expects for a single prediction.
    features_scaled = scaler.transform(features)
    #Scales the features using the same scaler from training
    prediction = model.predict(features_scaled, verbose=0)
    horizon_minutes = list(range(15, 361, 15))
    #Creates [15, 30, 45, ..., 360] — the 24 forecast horizons in minutes.
    results = {f"{m}min": float(prediction[0][i]) for i, m in enumerate(horizon_minutes)}
    #Builds a dictionary like {"15min": 1234.5, "30min": 1245.2, ...}. prediction[0] gets the first (only) row
    return {"forecast": results}

#the output would be as such:
'''
{
  "forecast": {
    "15min": 1234.5,
    "30min": 1245.2,
    "45min": 1260.1,
    ...
  }
}
'''

#to run it locally - uvicorn api:app --host 0.0.0.0 --port 8000

#can go to http://localhost:8000/docs - where its running locally and get the endpoints- both health and predict

#To get the predictions: we have to input
#{
#"features": [1.23, 4.56, 7.89, 2.34, ...]
#}

#so to get those features we can just take one row from the X_test[0]