"""All experiment settings and hyperparameter grids live in this file."""

from pathlib import Path

import numpy as np

DATA_ROOT = Path("./nbaiot")

# Use None to run every device folder found under DATA_ROOT.
# DEVICE_NAMES = [
#     "Danmini_Doorbell",
#     "Ecobee_Thermostat",
#     "Philips_B120N10_Baby_Monitor",
# ]
DEVICE_NAMES = None
OUTPUT_DIR = Path("./results")
SEED = 42

# Each supervised training run uses this many examples per class.
TRAINING_SIZES = [1000, 2000, 4000, 8000, 16000]

# Data loading and fixed split settings.
CSV_CHUNK_ROWS = 100000
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.20
MAX_ROWS_PER_FILE = int(
    np.ceil(max(TRAINING_SIZES) / TRAIN_FRACTION)
)  # reservoir sample

# Avoid huge test-time profiling runs while retaining representative samples.
MAX_TEST_ROWS_FOR_PROFILING = 10000
LATENCY_ROWS = 1000

# CPU profiling. All candidates are run with each configured CPU limit.
CPU_WORKERS = [1, 2]

# Hyperparameter sweeps. Every combination is evaluated at every training size.
AUTOENCODER_GRID = {
    "hidden_layer_sizes": [
        # (128, 64, 32, 16, 8, 16, 32, 64, 128),
        # (128, 64, 32, 16, 32, 64, 128),
        # (128, 64, 32, 64, 128),
        # (128, 64, 128),
        # (128),
        (64, 32, 16, 8, 16, 32, 64),
        (64, 32, 16, 32, 64),
        (64, 32, 64),
        # (64),
        (32, 16, 8, 16, 32),
        (32, 16, 32),
        # (32),
        # (16, 8, 16),
        # (16),
        # (8),
    ],
    "alpha": list(np.logspace(-9, -14, num=4, base=2.0)),
    "learning_rate_init": list(np.logspace(-9, -14, num=4, base=2.0)),
}
RANDOM_FOREST_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [12, 24, None],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt", 0.7],
}
MLP_GRID = {
    "hidden_layer_sizes": [
        # (128, 64, 32, 16, 8),
        # (128, 64, 32, 16),
        # (128, 64, 32),
        # (128, 64),
        # (128),
        (64, 32, 16, 8),
        (64, 32, 16),
        (64, 32),
        # (64),
        (32, 16, 8),
        (32, 16),
        # (32),
        # (16, 8),
        # (16),
        # (8),
    ],
    "alpha": list(np.logspace(-9, -14, num=4, base=2.0)),
    "learning_rate_init": list(np.logspace(-9, -14, num=4, base=2.0)),
}

# Common estimator settings.
MAX_ITER = 200
EARLY_STOPPING = True
BATCH_SIZE = 256
VALIDATION_METRIC = "f1"
