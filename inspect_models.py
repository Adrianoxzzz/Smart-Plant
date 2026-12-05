import pickle
from pathlib import Path

MODEL_DIR = Path("Machine Learning/models")

for file in MODEL_DIR.glob("*.pkl"):

    print("\n" + "=" * 60)
    print(f"FILE: {file.name}")
    print("=" * 60)

    with open(file, "rb") as f:
        obj = pickle.load(f)

    print("Object type:", type(obj))

    if isinstance(obj, dict):

        for key, value in obj.items():

            print(f"\nKey: {key}")
            print("Type:", type(value))

            if hasattr(value, "shape"):
                print("Shape:", value.shape)
            else:
                print("Value:", repr(value)[:500])

    else:

        for attribute in [
            "n_features_in_",
            "feature_names_in_",
            "mean_",
            "scale_",
            "data_min_",
            "data_max_"
        ]:
            if hasattr(obj, attribute):
                print(f"{attribute}: {getattr(obj, attribute)}")