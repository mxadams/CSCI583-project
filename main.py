import datetime
import itertools
import json
import time

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from config import (
    CPU_WORKERS,
    DATA_ROOT,
    DEVICE_NAMES,
    OUTPUT_DIR,
    SEED,
    TRAINING_SIZES,
)
from data import (
    balanced_training_data,
    benign_training_data,
    load_device,
)
from models import (
    ResourceMonitor,
    build_model,
    classification_metrics,
    grid_combinations,
    measure_inference,
    model_file_size,
    model_grid,
    test_predictions,
    validation_predictions,
)


def main():
    program_start_time = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device_dirs = (
        [DATA_ROOT / name for name in DEVICE_NAMES]
        if DEVICE_NAMES is not None
        else sorted(p for p in DATA_ROOT.iterdir() if p.is_dir())
    )
    missing = [str(p) for p in device_dirs if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Device directories not found. Set DATA_ROOT correctly: "
            + ", ".join(missing)
        )
    all_results = []
    num_jobs = 0
    for _ in device_dirs:
        for model_name in ("autoencoder", "mlp", "random_forest"):
            for _ in itertools.product(
                TRAINING_SIZES, CPU_WORKERS, grid_combinations(model_grid(model_name))
            ):
                num_jobs += 1
    job_counter = 0
    for device_index, device_dir in enumerate(device_dirs):
        print(f"\n=== Loading {device_dir.name} ===", flush=True)
        partitions = load_device(device_dir)
        X_train, y_train = partitions["train"]
        X_val, y_val = partitions["validation"]
        X_test, y_test = partitions["test"]
        print(
            f"Rows: train={len(y_train):,}, validation={len(y_val):,}, "
            f"test={len(y_test):,}; features={X_train.shape[1]}",
            flush=True,
        )
        for model_name in ("autoencoder", "mlp", "random_forest"):
            for training_size in TRAINING_SIZES:
                if model_name == "autoencoder":
                    X_fit = benign_training_data(
                        X_train,
                        y_train,
                        training_size,
                        SEED + device_index * 100 + training_size,
                    )
                    y_fit = None
                else:
                    X_fit, y_fit = balanced_training_data(
                        X_train,
                        y_train,
                        training_size,
                        SEED + device_index * 100 + training_size,
                    )
                for workers, params in itertools.product(
                    CPU_WORKERS, grid_combinations(model_grid(model_name))
                ):
                    run_seed = SEED + device_index
                    model = build_model(model_name, params, run_seed, workers)
                    job_counter += 1
                    current_time_elapsed = datetime.timedelta(
                        seconds=time.perf_counter() - program_start_time
                    )
                    time_per_job = current_time_elapsed / job_counter
                    est_time_left = time_per_job * (num_jobs - job_counter)
                    est_finish_time = datetime.datetime.now() + est_time_left
                    print(
                        f"Job {str(job_counter).zfill(len(str(num_jobs)))}/{num_jobs} | Est. Finish {est_finish_time} | {device_dir.name} | {model_name} | n={training_size} | workers={workers} | {params}",
                        flush=True,
                    )
                    with threadpool_limits(limits=workers):
                        with ResourceMonitor() as monitor:
                            if model_name == "autoencoder":
                                model.fit(X_fit, X_fit)
                            else:
                                model.fit(X_fit, y_fit)
                        fit_wall = monitor.wall_seconds
                        fit_cpu = monitor.cpu_seconds
                        peak_rss = monitor.peak_rss
                        cpu_util = monitor.cpu_utilization
                        val_pred, threshold = validation_predictions(
                            model_name, model, X_val, y_val
                        )
                        val_metrics = classification_metrics(y_val, val_pred)
                        record = {
                            "device": device_dir.name,
                            "model": model_name,
                            "training_size_per_class_or_benign": training_size,
                            "cpu_workers": workers,
                            "hyperparameters": json.dumps(params, sort_keys=True),
                            "threshold": threshold,
                            "validation_precision": val_metrics["precision"],
                            "validation_recall": val_metrics["recall"],
                            "validation_f1": val_metrics["f1"],
                            "validation_false_positive_rate": val_metrics[
                                "false_positive_rate"
                            ],
                            "training_time_s": fit_wall,
                            "training_cpu_time_s": fit_cpu,
                            "peak_rss_B": peak_rss,
                            "cpu_utilization_percent": cpu_util,
                        }
                        record["_model"] = model
                        all_results.append(record)
        device_rows = [r for r in all_results if r["device"] == device_dir.name]
        winners = {}
        for row in device_rows:
            key = (row["model"], row["training_size_per_class_or_benign"])
            if (
                key not in winners
                or row["validation_f1"] > winners[key]["validation_f1"]
            ):
                winners[key] = row
        for key, winner in winners.items():
            model = winner["_model"]
            with threadpool_limits(limits=winner["cpu_workers"]):
                predictions = test_predictions(
                    winner["model"], model, X_test, winner["threshold"]
                )
                test_metrics = classification_metrics(y_test, predictions)
                inference = measure_inference(winner["model"], model, X_test)
                size_bytes = model_file_size(model)
            winner.update(test_metrics)
            winner.update(inference)
            winner["model_size_B"] = size_bytes
            winner["test_rows"] = len(y_test)
            winner["feature_count"] = X_test.shape[1]
            winner.pop("_model", None)
        all_results = [
            r
            for r in all_results
            if r["device"] != device_dir.name or "_model" not in r
        ]
        pd.DataFrame(list(winners.values())).to_csv(
            OUTPUT_DIR / f"{device_dir.name}_results.csv", index=False
        )
    results = pd.DataFrame(all_results)
    results.to_csv(OUTPUT_DIR / "all_results.csv", index=False)
    make_plots(results)
    print(f"\nFinished. Results saved to: {OUTPUT_DIR.resolve()}")


def make_plots(results):
    matplotlib.use("Agg")
    metrics = [
        ("f1", "F1 score", "training_time_s", "Training time (seconds)"),
        ("f1", "F1 score", "peak_rss_B", "Peak RSS (bytes)"),
        ("f1", "F1 score", "latency_p95_ms", "P95 latency (ms)"),
        ("f1", "F1 score", "latency_p50_ms", "P50 latency (ms)"),
        ("f1", "F1 score", "model_size_B", "Model size (bytes)"),
        ("f1", "F1 score", "throughput_rows_per_s", "Throughput (rows/second)"),
    ]
    for y_col, y_label, x_col, x_label in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for model_name, group in results.groupby("model"):
            ax.scatter(group[x_col], group[y_col], label=model_name, alpha=0.7)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f"{y_label} versus {x_label}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{y_col}_vs_{x_col}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
