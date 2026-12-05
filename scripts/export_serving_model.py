"""Export the trained champion model into an MLflow PyFunc bundle for serving."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mlflow.pyfunc
import numpy as np
from mlflow.models import infer_signature

from dengue_mlops.modeling.pyfunc_wrapper import DengueMLflowWrapper
from dengue_mlops.modeling.registry import REGISTRY_DIR, load_champion


def export_serving_model(
    output_dir: Path = Path("models/mlflow_serving_model"), registry_dir: Path = REGISTRY_DIR
) -> Path:
    model, metadata = load_champion(registry_dir=registry_dir)
    feature_names: list[str] = list(metadata.get("features", []))
    if not feature_names:
        raise ValueError("Champion metadata does not define any feature names.")

    if output_dir.exists():
        shutil.rmtree(output_dir)

    raw_rows = [[0.0] * len(feature_names)]
    sample_input = np.array(raw_rows, dtype=float)
    sample_output = np.array(model.predict(raw_rows), dtype=float)
    signature = infer_signature(sample_input, sample_output)

    wrapper = DengueMLflowWrapper(model=model, feature_names=feature_names)
    mlflow.pyfunc.save_model(
        path=str(output_dir),
        python_model=wrapper,
        signature=signature,
        input_example=sample_input,
        pip_requirements=[
            f"mlflow=={mlflow.__version__}",
            "cloudpickle==3.1.2",
            "numpy<2.4",
            "pandas",
            "scikit-learn",
        ],
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export champion model to MLflow PyFunc directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/mlflow_serving_model"),
        help="Destination directory for MLflow PyFunc artifact",
    )
    parser.add_argument(
        "--registry-dir",
        type=Path,
        default=REGISTRY_DIR,
        help="Directory containing champion_model.json and model_metadata.json",
    )
    args = parser.parse_args()
    out = export_serving_model(output_dir=args.output, registry_dir=args.registry_dir)
    print(f"Exported MLflow PyFunc serving model to: {out}")


if __name__ == "__main__":
    main()
