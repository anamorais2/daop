"""Check the paper settings without training or downloading data."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def check():
    script = Path(__file__).resolve().parent / "main_sl_medmnist_val.py"
    datasets = {"breastmnist": 2, "dermamnist": 7, "pneumoniamnist": 2, "organcmnist": 11}
    with tempfile.TemporaryDirectory() as output:
        env = dict(os.environ, RESULTS_BASE_DIR=output, NO_ALBUMENTATIONS_UPDATE="1")
        for key in ("NUM_CLASSES_MEDMNIST", "DATA_FLAG", "RESNET_FLAG", "RANDOM_SEARCH"):
            env.pop(key, None)
        for dataset, classes in datasets.items():
            for model in ("resnet18", "resnet50"):
                for random in ("false", "true"):
                    settings = dict(env, DATA_FLAG=dataset, RESNET_FLAG=model, RANDOM_SEARCH=random)
                    engine = "EA_medmnist_val" + ("_RandomSearch" if random == "true" else "")
                    result = subprocess.check_output(
                        [sys.executable, str(script), "--dry-run"], env=settings, text=True
                    )
                    expected = [
                        f"Engine: {engine}", f"Dataset: {dataset} ({classes} classes)",
                        f"Model: {model}", f"Seeds: {list(range(1, 11))}",
                        "Evaluations per seed: 1000", "Epochs: 100, batch size: 128"
                    ]
                    for line in expected:
                        if line not in result.splitlines():
                            raise RuntimeError(f"Missing {line} in {result}")
                    print(dataset, model, engine, "OK", flush=True)
        if list(Path(output).iterdir()):
            raise RuntimeError("The dry run wrote experiment files")


if __name__ == "__main__":
    check()
