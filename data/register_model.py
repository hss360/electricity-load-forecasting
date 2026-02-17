import mlflow
from pathlib import Path

def main():
    current_path = Path.cwd()
    parent_path = current_path.parent
    models_dir = parent_path / "src" / "models"

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("electricity-demand-forecast")

    with open(models_dir / "run_id.txt", "r") as f:
        best_run_id = f.read().strip()

    model_uri = f"runs:/{best_run_id}/model"
    result = mlflow.register_model(model_uri, "electricity-demand-forecaster")
    print(f"Model registered: {result.name}, version: {result.version}")

if __name__ == "__main__":
    main()