import numpy as np
import pandas as pd
import os
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import json
import mlflow
import mlflow.sklearn
import mlflow.keras

def main():


    current_path = Path.cwd()
    parent_path = current_path.parent
    input_path_x = parent_path / "src" / "data" / "processed" /"features"/"X.parquet"
    input_path_y = parent_path / "src" / "data" / "processed" /"features"/"y.parquet"

    models_dir = parent_path / "src" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    X = pd.read_parquet(input_path_x)
    y = pd.read_parquet(input_path_y)

    split_id = int(0.9*len(X))

    X_train_df, X_test_df = X.iloc[:split_id], X.iloc[split_id:]
    y_train_df, y_test_df = y.iloc[:split_id], y.iloc[split_id:]

    features_dir = parent_path / "src" / "data" / "processed" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    X_test_df.to_parquet(features_dir / "X_test.parquet")
    y_test_df.to_parquet(features_dir / "y_test.parquet")


    X_train = X_train_df.to_numpy(np.float32)
    X_test  = X_test_df.to_numpy(np.float32)
    y_train = y_train_df.to_numpy(np.float32)
    y_test  = y_test_df.to_numpy(np.float32)


    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)


    print(f"The shape of the train data set is {X_train.shape}\n The shape of the train data set is {X_test.shape}")


#These are the model parameters
    array_of_neurons =[16, 16, 32]
    input_shape = X_train.shape[1] #This gives the number of columns
    output_shape = y_train.shape[1]
    learning_rate=0.0008
    epochs=250

    def build_model(array_of_neurons,input_shape,output_shape,learning_rate,epochs):
        model = keras.Sequential()
        model.add(layers.Input(shape=(input_shape,)))
        for neuron in array_of_neurons:
            model.add(layers.Dense(neuron,activation='relu'))
        model.add(layers.Dense(output_shape))
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")])
    
        return model



    model = build_model(array_of_neurons,input_shape,output_shape,learning_rate,epochs)

    mlflow.set_experiment("electricity-demand-forecast")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("learning_rate",learning_rate)
        mlflow.log_param("neurons",str(array_of_neurons))  

        history = model.fit(X_train,y_train,shuffle=False,batch_size=256,epochs=epochs,validation_split=0.1,verbose=1)

        final_training_loss = history.history["loss"][-1]
        final_val_loss = history.history["val_loss"][-1]

        mlflow.log_metric("train_loss",final_training_loss)
        mlflow.log_metric("val_loss",final_val_loss)

        mlflow.log_metric("train_mae", history.history["mae"][-1])
        mlflow.log_metric("val_mae", history.history["val_mae"][-1])

        mlflow.keras.log_model(model,"model") #dumps the Keras model into MLflow

        for epoch in range(epochs):
            mlflow.log_metric("loss_curve", history.history["loss"][epoch], step=epoch)
            mlflow.log_metric("val_loss_curve", history.history["val_loss"][epoch], step=epoch)

        model.save(models_dir / "nn_demand_forecaster.keras") #This saves the model to the local fdisc
        joblib.dump(scaler, models_dir / "scaler.pkl")# This saves the scaler to the local disc

        mlflow.log_artifact(str(models_dir / "scaler.pkl"))
        #Takes the local scaler.pkl file (from the local directory) and copies it into MLflow's
        #  storage under this run's artfacts tab: 
        #It doesn't move or delete the local file — it just uploads a copy to MLflow

        with open(models_dir / "run_id.txt", "w") as f:
            f.write(run_id)


    config = {
        "array_of_neurons": array_of_neurons,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": 256,
        "train_split": 0.9
    }

    with open(models_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    pd.DataFrame(history.history).to_csv(
        models_dir / "training_history.csv",
        index=False
    )

if __name__ == "__main__":
    main()