"""Task 1: YAML-driven training entry point.
Usage (from the repository root):
  python lab06/src/train.py --config lab06/configs/base.yaml
  python lab06/src/train.py --config lab06/configs/base.yaml --set optim.name=sgd optim.lr=0.05
Prints the final result as JSON on the last line."""
import argparse
import json

from pipeline import load_config, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. data.batch_size=128")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    res = train(cfg, log_to_mlflow=not a.no_mlflow)
    res["config"] = cfg
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
