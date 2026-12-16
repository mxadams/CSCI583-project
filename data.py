from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CSV_CHUNK_ROWS,
    MAX_ROWS_PER_FILE,
    SEED,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)


def reservoir_sample_csv(path: Path, limit: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    reservoir = None
    seen = 0
    columns = None
    for chunk in pd.read_csv(path, chunksize=CSV_CHUNK_ROWS):
        chunk = chunk.apply(pd.to_numeric, errors="coerce")
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        if columns is None:
            columns = list(chunk.columns)
            reservoir = np.empty((limit, len(columns)), dtype=np.float32)
        values = chunk.reindex(columns=columns).to_numpy(dtype=np.float32)
        for row in values:
            seen += 1
            if seen <= limit:
                reservoir[seen - 1] = row
            else:
                j = int(rng.integers(0, seen))
                if j < limit:
                    reservoir[j] = row
    if reservoir is None or seen == 0:
        raise ValueError(f"No usable rows found in {path}")
    return pd.DataFrame(
        reservoir[: min(seen, limit)],
        columns=columns,
        dtype=np.float32,
    )


def split_one_file(frame: pd.DataFrame, seed: int):
    if len(frame) < 5:
        raise ValueError(f"Not enough rows to split a file (found {len(frame)}).")
    train, remainder = train_test_split(
        frame, train_size=TRAIN_FRACTION, random_state=seed, shuffle=True
    )
    val_share_of_remainder = VALIDATION_FRACTION / (1.0 - TRAIN_FRACTION)
    validation, test = train_test_split(
        remainder,
        train_size=val_share_of_remainder,
        random_state=seed + 1,
        shuffle=True,
    )
    return train, validation, test


def load_device(device_dir: Path):
    partitions = {"train": [], "validation": [], "test": []}
    csv_files = [device_dir / "benign_traffic.csv"]
    csv_files += sorted((device_dir / "gafgyt_attacks").glob("*.csv"))
    csv_files += sorted((device_dir / "mirai_attacks").glob("*.csv"))
    csv_files = [p for p in csv_files if p.exists()]
    if not csv_files:
        raise FileNotFoundError(f"No dataset CSV files found in {device_dir}")
    feature_columns = None
    for file_index, path in enumerate(csv_files):
        frame = reservoir_sample_csv(path, MAX_ROWS_PER_FILE, SEED + file_index)
        if feature_columns is None:
            feature_columns = list(frame.columns)
        else:
            frame = frame.reindex(columns=feature_columns)
        frame = frame.dropna()
        if len(frame) < 5:
            continue
        label = 0 if path.name == "benign_traffic.csv" else 1
        pieces = split_one_file(frame, SEED + 10_000 + file_index)
        for key, part in zip(("train", "validation", "test"), pieces):
            partitions[key].append(
                (
                    part.to_numpy(dtype=np.float32, copy=True),
                    np.full(len(part), label, dtype=np.int8),
                )
            )
    result = {}
    for key, items in partitions.items():
        if not items:
            raise ValueError(f"Empty {key} partition for {device_dir.name}")
        result[key] = (
            np.concatenate([item[0] for item in items]),
            np.concatenate([item[1] for item in items]),
        )

    for key in ("validation", "test"):
        if len(np.unique(result[key][1])) != 2:
            raise ValueError(
                f"{device_dir.name}: {key} partition must contain benign "
                "and attack rows."
            )
    return result


def balanced_training_data(X, y, per_class, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        if len(indices) == 0:
            raise ValueError(f"Training partition has no class {label}")
        chosen.extend(
            rng.choice(indices, size=min(per_class, len(indices)), replace=False)
        )
    chosen = np.asarray(chosen)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def benign_training_data(X, y, count, seed):
    indices = np.flatnonzero(y == 0)
    if len(indices) == 0:
        raise ValueError("No benign examples in training partition")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=min(count, len(indices)), replace=False)
    return X[chosen]
