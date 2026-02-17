from ingest import ingest_pipeline
from preprocess import main as preprocess
from validate import main as validate
from build_features import main as build_features
from split_xy import main as split_xy
from training_model import main as train
from evaluate_model import main as evaluate
from register_model import main as register

if __name__ == "__main__":
    print("=" * 50)
    print("STEP 1: Ingesting data")
    print("=" * 50)
    ingest_pipeline()

    print("\n" + "=" * 50)
    print("STEP 2: Preprocessing")
    print("=" * 50)
    preprocess()

    print("\n" + "=" * 50)
    print("STEP 3: Validating")
    print("=" * 50)
    validate()

    print("\n" + "=" * 50)
    print("STEP 4: Building features")
    print("=" * 50)
    build_features()

    print("\n" + "=" * 50)
    print("STEP 5: Splitting X and y")
    print("=" * 50)
    split_xy()

    print("\n" + "=" * 50)
    print("STEP 6: Training model")
    print("=" * 50)
    train()

    print("\n" + "=" * 50)
    print("STEP 7: Evaluating model")
    print("=" * 50)
    evaluate()

    print("\n" + "=" * 50)
    print("STEP 8: Registering model")
    print("=" * 50)
    register()

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETE")
    print("=" * 50)