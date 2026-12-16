import itertools
import os
import tempfile
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    AUTOENCODER_GRID,
    BATCH_SIZE,
    EARLY_STOPPING,
    LATENCY_ROWS,
    MAX_ITER,
    MAX_TEST_ROWS_FOR_PROFILING,
    MLP_GRID,
    RANDOM_FOREST_GRID,
)


def grid_combinations(grid):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


class Autoencoder:
    def __init__(self, params, seed):
        self.params = params
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.estimator = MLPRegressor(
            **params,
            max_iter=MAX_ITER,
            batch_size=BATCH_SIZE,
            early_stopping=EARLY_STOPPING,
            random_state=seed,
            shuffle=True,
            solver="adam",
        )

    def fit(self, X, _unused=None):
        X = self.imputer.fit_transform(X)
        Z = self.scaler.fit_transform(X)
        self.estimator.fit(Z, Z)
        return self

    def predict(self, X):
        X = self.imputer.transform(X)
        Z = self.scaler.transform(X)
        reconstructed = self.estimator.predict(Z)
        return self.scaler.inverse_transform(reconstructed)

    def anomaly_score(self, X):
        X = self.imputer.transform(X)
        Z = self.scaler.transform(X)
        reconstructed = self.estimator.predict(Z)
        return np.mean(np.square(Z - reconstructed), axis=1)


def build_model(model_name, params, seed, workers):
    if model_name == "autoencoder":
        return Autoencoder(params, seed)
    if model_name == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                **params,
                n_jobs=workers,
                random_state=seed,
                class_weight="balanced_subsample",
            ),
        )
    if model_name == "mlp":
        estimator = MLPClassifier(
            **params,
            max_iter=MAX_ITER,
            batch_size=BATCH_SIZE,
            early_stopping=EARLY_STOPPING,
            random_state=seed,
            shuffle=True,
        )
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), estimator
        )
    raise ValueError(f"Unknown model: {model_name}")


def anomaly_scores(model, X):
    return model.anomaly_score(X)


def best_f1_threshold(y_true, scores):
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 201)))
    best = (-1.0, float(candidates[0]))
    for threshold in candidates:
        predictions = (scores > threshold).astype(np.int8)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best[0]:
            best = (score, float(threshold))
    return best[1]


def classification_metrics(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


class ResourceMonitor:
    def __init__(self, interval=0.02):
        self.process = psutil.Process(os.getpid())
        self.interval = interval
        self.peak_rss = self.process.memory_info().rss
        self.cpu_samples = []
        self.running = False

    def _sample(self):
        while self.running:
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
                self.cpu_samples.append(self.process.cpu_percent(interval=None))
                time.sleep(self.interval)
            except psutil.Error:
                break

    def __enter__(self):
        self.running = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        self.cpu_start = time.process_time()
        self.wall_start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.running = False
        self.thread.join()
        self.cpu_seconds = time.process_time() - self.cpu_start
        self.wall_seconds = time.perf_counter() - self.wall_start
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        self.cpu_utilization = (
            float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0
        )


def detector_scores(model_name, model, X):
    if model_name == "autoencoder":
        return model.anomaly_score(X)
    return model.predict_proba(X)[:, 1]


def measure_inference(model_name, model, X):
    n = min(len(X), MAX_TEST_ROWS_FOR_PROFILING)
    sample = X[:n]
    start = time.perf_counter()
    detector_scores(model_name, model, sample)
    elapsed = max(time.perf_counter() - start, 1e-12)
    throughput = n / elapsed
    latency_sample = sample[: min(len(sample), LATENCY_ROWS)]
    row_times = []
    for row in latency_sample:
        start = time.perf_counter()
        detector_scores(model_name, model, row.reshape(1, -1))
        row_times.append(time.perf_counter() - start)
    return {
        "throughput_rows_per_s": throughput,
        "latency_p50_ms": float(np.percentile(row_times, 50) * 1000),
        "latency_p95_ms": float(np.percentile(row_times, 95) * 1000),
    }


def model_file_size(model):
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "model.joblib"
        joblib.dump(model, path, compress=3)
        return path.stat().st_size


def model_grid(model_name):
    return {
        "autoencoder": AUTOENCODER_GRID,
        "random_forest": RANDOM_FOREST_GRID,
        "mlp": MLP_GRID,
    }[model_name]


def validation_predictions(model_name, model, X, y):
    if model_name == "autoencoder":
        scores = anomaly_scores(model, X)
    else:
        scores = model.predict_proba(X)[:, 1]
    threshold = best_f1_threshold(y, scores)
    return (scores > threshold).astype(np.int8), threshold


def test_predictions(model_name, model, X, threshold):
    if model_name == "autoencoder":
        scores = anomaly_scores(model, X)
    else:
        scores = model.predict_proba(X)[:, 1]
    return (scores > threshold).astype(np.int8)
