"""Compare a learnable spectral mask with its frozen initialization.

The two variants use the same TimeKAN model, training code, data, seed and
per-horizon hyperparameters. Only --freq_mask_mode differs:
    full       -> learnable_soft
    fixed_mask -> fixed_soft

From TimeKAN5_experiment/:
    python ablation/run_fixed_spectral_allocation.py --datasets ETTm1 Weather
    python ablation/run_fixed_spectral_allocation.py --datasets ETTh1 --dry-run
    python ablation/run_fixed_spectral_allocation.py --seeds 2021 0 2022
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "ablation" / "fixed_spectral_allocation_results"
HORIZONS = (96, 192, 336, 720)
MODES = {"full": "learnable_soft", "fixed_mask": "fixed_soft"}

# Values from the effective python run.py arguments, not the shell variables
# that appeared above the commands. Each dataset/horizon has its own fixed
# configuration; both variants receive exactly the same values.
CONFIGS = {
    "ETTh1": {
        "freq": "h", "file": "ETTh1.csv", "directory": "ETT-small",
        "data": "ETTh1", "channels": 7, "batch_size": 32, "factor": 1,
        "by_horizon": {
            96:  dict(seq_len=96,  e_layers=1, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.01,
                      train_epochs=10, patience=10, dropout=0.2,
                      begin_order=0, lradj="type1"),
            192: dict(seq_len=96,  e_layers=1, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.01,
                      train_epochs=10, patience=10, dropout=0.2,
                      begin_order=0, lradj="type1"),
            336: dict(seq_len=92,  e_layers=1, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.007,
                      train_epochs=10, patience=10, dropout=0.3,
                      begin_order=0, lradj="TST"),
            720: dict(seq_len=92,  e_layers=1, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.007,
                      train_epochs=10, patience=10, dropout=0.3,
                      begin_order=0, lradj="TST"),
        },
    },
    "ETTm2": {
        "freq": "t", "file": "ETTm2.csv", "directory": "ETT-small",
        "data": "ETTm2", "channels": 7, "batch_size": 32, "factor": 1,
        "by_horizon": {
            96:  dict(seq_len=512, e_layers=2, down_sampling_layers=2,
                      d_model=32, d_ff=32, learning_rate=0.01,
                      train_epochs=10, patience=5, dropout=0.2,
                      begin_order=0, lradj="TST"),
            192: dict(seq_len=96,  e_layers=2, down_sampling_layers=2,
                      d_model=16, d_ff=32, learning_rate=0.007,
                      train_epochs=10, patience=5, dropout=0.3,
                      begin_order=0, lradj="TST"),
            336: dict(seq_len=96,  e_layers=2, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.005,
                      train_epochs=20, patience=5, dropout=0.2,
                      begin_order=1, lradj="TST"),
            720: dict(seq_len=96,  e_layers=2, down_sampling_layers=1,
                      d_model=16, d_ff=32, learning_rate=0.005,
                      train_epochs=10, patience=5, dropout=0.2,
                      begin_order=1, lradj="TST"),
        },
    },
    "ETTm1": {
        "freq": "h", "file": "ETTm1.csv", "directory": "ETT-small",
        "data": "ETTm1", "channels": 7, "batch_size": 32, "factor": 1,
        "by_horizon": {
            horizon: dict(
                seq_len=96, e_layers=2, down_sampling_layers=2,
                d_model=16, d_ff=32, learning_rate=0.005,
                train_epochs=10, patience=10, dropout=0.2,
                begin_order=0, lradj="type1",
            ) for horizon in HORIZONS
        },
    },
    "Weather": {
        # Mirrors the existing audited Weather ablation command, including
        # run.py's default time-feature frequency when --freq was omitted.
        "freq": "h", "file": "weather.csv", "directory": "weather",
        "data": "custom", "channels": 21, "batch_size": 32, "factor": 3,
        "by_horizon": {
            horizon: dict(
                seq_len=96, e_layers=2, down_sampling_layers=2,
                d_model=16, d_ff=32, learning_rate=0.02,
                train_epochs=20, patience=10, dropout=0.1,
                begin_order=1, lradj="type1",
            ) for horizon in HORIZONS
        },
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CONFIGS,
                        default=["ETTh1", "ETTm2"])
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS,
                        default=list(HORIZONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2021])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dataset-root", type=Path, default=None,
                        help="override CSV directory when running one dataset")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def data_root(dataset, args):
    return (args.dataset_root if args.dataset_root is not None else
            ROOT / "dataset" / CONFIGS[dataset]["directory"]).resolve()


def paths(dataset, horizon, seed, variant):
    # The model ID is unique even if the user later changes the --comment.
    model_id = f"FSA_{dataset}_{variant}_p{horizon}_s{seed}"
    cfg = CONFIGS[dataset]["by_horizon"][horizon]
    setting = (
        f"long_term_forecast_{model_id}_fixed_spectral_allocation_"
        f"TimeKAN_{dataset}_sl{cfg['seq_len']}_pl{horizon}_"
        f"dm{cfg['d_model']}_nh4_el{cfg['e_layers']}_dl1_df{cfg['d_ff']}_"
        f"fc{CONFIGS[dataset]['factor']}_ebtimeF_dtTrue_fsa_0"
    )
    return (model_id, setting, ROOT / "checkpoints" / setting / "checkpoint.pth",
            ROOT / "results" / setting)


def command(dataset, horizon, seed, variant, args):
    cfg = CONFIGS[dataset]["by_horizon"][horizon]
    model_id, _, _, _ = paths(dataset, horizon, seed, variant)
    return [
        sys.executable, "-u", "run.py",
        "--task_name", "long_term_forecast", "--is_training", "1",
        "--root_path", str(data_root(dataset, args)),
        "--data_path", CONFIGS[dataset]["file"],
        "--model_id", model_id, "--model", "TimeKAN",
        "--data", CONFIGS[dataset]["data"],
        "--features", "M", "--freq", CONFIGS[dataset]["freq"],
        "--seq_len", str(cfg["seq_len"]), "--label_len", "0",
        "--pred_len", str(horizon),
        "--enc_in", str(CONFIGS[dataset]["channels"]),
        "--c_out", str(CONFIGS[dataset]["channels"]),
        "--factor", str(CONFIGS[dataset]["factor"]),
        "--d_model", str(cfg["d_model"]), "--d_ff", str(cfg["d_ff"]),
        "--e_layers", str(cfg["e_layers"]),
        "--down_sampling_layers", str(cfg["down_sampling_layers"]),
        "--down_sampling_window", "2",
        "--learning_rate", str(cfg["learning_rate"]),
        "--train_epochs", str(cfg["train_epochs"]),
        "--patience", str(cfg["patience"]),
        "--batch_size", str(CONFIGS[dataset]["batch_size"]),
        "--begin_order", str(cfg["begin_order"]),
        "--dropout", str(cfg["dropout"]), "--lradj", cfg["lradj"],
        "--pct_start", "0.2", "--kan_alpha", "0.25",
        "--kan_beta", "1.75", "--freq_mask_cutoff", "0.5",
        "--freq_mask_slope", "4.0",
        "--freq_mask_mode", MODES[variant],
        "--seed", str(seed), "--gpu", str(args.gpu),
        "--num_workers", str(args.num_workers),
        "--des", "fsa", "--comment", "fixed_spectral_allocation",
        "--itr", "1", "--no_save_visuals", "--skip_epoch_test_eval",
    ]


def complete(checkpoint, result_dir):
    return checkpoint.is_file() and all(
        (result_dir / name).is_file()
        for name in ("metrics.npy", "pred.npy", "true.npy")
    )


def read_metrics(result_dir):
    metrics = np.load(result_dir / "metrics.npy")
    if metrics.size < 2 or not np.isfinite(metrics[:2]).all():
        raise RuntimeError(f"Invalid metrics: {result_dir}")
    pred = np.load(result_dir / "pred.npy", mmap_mode="r")
    true = np.load(result_dir / "true.npy", mmap_mode="r")
    if pred.shape != true.shape or pred.ndim != 3:
        raise RuntimeError(f"Prediction/target mismatch: {result_dir}")
    return float(metrics[1]), float(metrics[0])  # MSE, MAE


def main():
    args = parse_args()
    if args.dataset_root is not None and len(args.datasets) != 1:
        raise ValueError("--dataset-root requires exactly one dataset")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds are not allowed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        for dataset in args.datasets:
            file = data_root(dataset, args) / CONFIGS[dataset]["file"]
            if not file.is_file():
                raise FileNotFoundError(f"Missing dataset CSV: {file}")

    rows = []
    for dataset in args.datasets:
        for horizon in args.horizons:
            for seed in args.seeds:
                for variant in MODES:
                    _, setting, checkpoint, result_dir = paths(
                        dataset, horizon, seed, variant
                    )
                    cmd = command(dataset, horizon, seed, variant, args)
                    print("RUN:", subprocess.list2cmdline(cmd), flush=True)
                    if args.dry_run:
                        continue
                    if not args.force and complete(checkpoint, result_dir):
                        print("SKIP complete:", setting, flush=True)
                    else:
                        log_path = OUTPUT / f"{setting}.log"
                        with log_path.open("w", encoding="utf-8") as log:
                            process = subprocess.Popen(
                                cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                            )
                            assert process.stdout is not None
                            for line in process.stdout:
                                print(line, end="", flush=True)
                                log.write(line)
                            return_code = process.wait()
                        if return_code != 0:
                            raise RuntimeError(
                                f"Failed ({return_code}); see {log_path}"
                            )
                    if not complete(checkpoint, result_dir):
                        raise RuntimeError(f"Incomplete result: {setting}")
                    mse, mae = read_metrics(result_dir)
                    rows.append(dict(dataset=dataset, horizon=horizon, seed=seed,
                                     variant=variant, mask_mode=MODES[variant],
                                     mse=mse, mae=mae, result_dir=str(result_dir)))
                    print(f"DONE {dataset} {horizon} {seed} {variant}: "
                          f"MSE={mse:.6f} MAE={mae:.6f}", flush=True)

    if rows:
        out = OUTPUT / "runs.csv"
        with out.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} runs to {out}")

        by_pair = {}
        for row in rows:
            key = row["dataset"], row["horizon"], row["seed"]
            by_pair.setdefault(key, {})[row["variant"]] = row
        deltas = []
        for (dataset, horizon, seed), pair in by_pair.items():
            full = pair["full"]
            fixed = pair["fixed_mask"]
            deltas.append(dict(
                dataset=dataset, horizon=horizon, seed=seed,
                full_mse=full["mse"], fixed_mse=fixed["mse"],
                delta_mse_percent=100 * (fixed["mse"] - full["mse"]) / full["mse"],
                full_mae=full["mae"], fixed_mae=fixed["mae"],
            ))
        delta_path = OUTPUT / "paired_deltas.csv"
        with delta_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(deltas[0]))
            writer.writeheader()
            writer.writerows(deltas)
        print(f"Saved paired comparison to {delta_path}")


if __name__ == "__main__":
    main()