"""Validation-only staged ablation sweep for the ELEC576 stock project.

Run from the project folder with: python -u run_ablations.py
The existing final test period is deliberately not evaluated by this sweep.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "cnn": "train_cnn.py",
    "lstm": "train_lstm.py",
    "transformer": "train_transformer.py",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12,
                        help="Screening epochs per configuration; finalists can be trained longer.")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only-windows", action="store_true",
                        help="Run only the 15 window-length configurations.")
    args = parser.parse_args()

    out_root = ROOT / "outputs" / "ablations"
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    completed = 0

    def run(config, tag):
        nonlocal completed
        completed += 1
        arch = config["arch"]
        effective_seed = config.get("seed", args.seed)
        run_name = f"{tag}_{arch}_w{config['window']}_d{config['layers']}_h{config['width']}"
        default_dropout = 0.10 if arch == "transformer" else 0.20
        if config.get("dropout", default_dropout) != default_dropout:
            run_name += f"_drop{config['dropout']:g}"
        if config.get("feature_set", "all") != "all":
            run_name += f"_{config['feature_set']}"
        if config.get("loss", "mse") != "mse":
            run_name += f"_{config['loss']}"
        if config.get("monitor", "mse") != "mse":
            run_name += f"_{config['monitor']}"
        if config.get("learning_rate", 1e-3) != 1e-3:
            run_name += f"_lr{config['learning_rate']:g}"
        if config.get("weight_decay", 1e-4) != 1e-4:
            run_name += f"_wd{config['weight_decay']:g}"
        run_name += f"_s{effective_seed}"
        run_dir = out_root / run_name
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            print(f"[{completed}] Reusing completed {run_name}", flush=True)
            with metrics_path.open(encoding="utf-8") as f:
                metrics = json.load(f)
        else:
            command = [sys.executable, "-u", str(ROOT / SCRIPTS[arch]),
                       "--window", str(config["window"]),
                       "--width", str(config["width"]),
                       "--layers", str(config["layers"]),
                       "--dropout", str(config.get("dropout", 0.20 if arch != "transformer" else 0.10)),
                       "--feature-set", config.get("feature_set", "all"),
                       "--loss", config.get("loss", "mse"),
                       "--monitor", config.get("monitor", "mse"),
                       "--learning-rate", str(config.get("learning_rate", 1e-3)),
                       "--weight-decay", str(config.get("weight_decay", 1e-4)),
                       "--epochs", str(args.epochs), "--patience", str(args.patience),
                       "--batch-size", str(args.batch_size), "--seed", str(effective_seed),
                       "--skip-test", "--output-dir", str(run_dir)]
            print(f"\n[{completed}] {run_name}: {' '.join(command)}", flush=True)
            completed_process = subprocess.run(command, cwd=ROOT, check=False)
            if completed_process.returncode != 0 and not metrics_path.exists():
                raise subprocess.CalledProcessError(completed_process.returncode, command)
            if completed_process.returncode != 0:
                print(f"Training process exited with code {completed_process.returncode} after saving its metrics; keeping the completed run.", flush=True)
            with metrics_path.open(encoding="utf-8") as f:
                metrics = json.load(f)
        row = {**config, "run": run_name,
               "validation_loss": metrics["validation_loss_at_selected_checkpoint"],
               "validation_direction_accuracy_percent": metrics["validation_direction_accuracy_percent"],
               "train_end": metrics["train_end"],
               "validation_end": metrics["validation_end"]}
        results.append(row)
        with (out_root / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
            columns = sorted(set().union(*(r.keys() for r in results)))
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(results)
        return row

    window_rows = []
    for arch in SCRIPTS:
        for window in (5, 10, 20, 30, 60):
            window_rows.append(run({"arch": arch, "window": window,
                                    "width": 64, "layers": 2,
                                    "feature_set": "all", "loss": "mse"}, "window"))

    if args.only_windows:
        print(f"Window sweep complete. Results: {out_root / 'ablation_summary.csv'}")
        return

    # Select each family’s lookback using validation MSE, then vary width/depth.
    selected_windows = {}
    for arch in SCRIPTS:
        selected_windows[arch] = min(
            (r for r in window_rows if r["arch"] == arch),
            key=lambda r: r["validation_loss"])["window"]

    capacity_rows = []
    for arch in SCRIPTS:
        w = selected_windows[arch]
        for width in (32, 128):
            capacity_rows.append(run({"arch": arch, "window": w, "width": width,
                                      "layers": 2, "feature_set": "all", "loss": "mse"}, "capacity"))
        for layers in (1, 3):
            capacity_rows.append(run({"arch": arch, "window": w, "width": 64,
                                      "layers": layers, "feature_set": "all", "loss": "mse"}, "depth"))

    family_candidates = window_rows + capacity_rows
    best_config_row = min(family_candidates, key=lambda r: r["validation_loss"])
    best_config = {k: best_config_row[k] for k in ("arch", "window", "width", "layers")}
    best_arch = best_config["arch"]
    dropout_default = 0.10 if best_arch == "transformer" else 0.20

    # Probe whether the full OHLCV-derived feature set is useful, and whether
    # robust loss, direction-based checkpointing, or optimizer regularization help.
    for feature_set in ("close_only", "bar_volume", "price_only"):
        run({**best_config, "feature_set": feature_set, "loss": "mse"}, "feature")
    run({**best_config, "feature_set": "all", "loss": "huber"}, "loss")
    run({**best_config, "feature_set": "all", "loss": "mse", "monitor": "direction"}, "monitor")
    for learning_rate in (3e-4, 3e-3):
        run({**best_config, "feature_set": "all", "loss": "mse",
             "learning_rate": learning_rate}, "lr")
    for weight_decay in (0.0, 1e-2):
        run({**best_config, "feature_set": "all", "loss": "mse",
             "weight_decay": weight_decay}, "decay")
    for dropout in (0.0, 0.4):
        run({**best_config, "feature_set": "all", "loss": "mse",
             "dropout": dropout}, "dropout")

    # Also estimate seed sensitivity for the two best validation-MSE candidates.
    finalists = sorted(
        (r for r in results if r.get("loss", "mse") == "mse"),
        key=lambda r: r["validation_loss"]
    )[:2]
    for candidate in finalists:
        for seed in (7, 123):
            seeded = {k: candidate[k] for k in ("arch", "window", "width", "layers")}
            seeded.update({"feature_set": candidate.get("feature_set", "all"),
                           "loss": candidate.get("loss", "mse"), "seed": seed,
                           "learning_rate": candidate.get("learning_rate", 1e-3),
                           "weight_decay": candidate.get("weight_decay", 1e-4),
                           "dropout": candidate.get("dropout", 0.10 if candidate["arch"] == "transformer" else 0.20)})
            run(seeded, f"seed{seed}")

    print(f"\nAblation sweep complete. Results: {out_root / 'ablation_summary.csv'}")
    print("All sweep runs used validation only; the test split was not evaluated.")


if __name__ == "__main__":
    main()
