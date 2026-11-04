import json
from pathlib import Path

import numpy as np
import pandas as pd


TRAJECTORY_COLUMNS = [
    "_id",
    "timestamp",
    "x_position",
    "y_position",
    "direction",
    "length",
    "width",
    "coarse_vehicle_class",
    "fine_vehicle_class",
    "flags",
    "x_score",
    "y_score",
]


def load_raw_trajectories(json_path):
    """Load the raw I-24 MOTION JSON file."""
    json_path = Path(json_path)

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return pd.DataFrame(data)


def _safe_len(value):
    return (
        len(value)
        if isinstance(value, (list, tuple, np.ndarray))
        else -1
    )


def clean_trajectory_table(df):
    """
    Keep trajectory rows whose timestamp, x-position, and y-position
    arrays are nonempty and have equal lengths.
    """
    missing = set(TRAJECTORY_COLUMNS) - set(df.columns)

    if missing:
        raise KeyError(
            f"Missing required I-24 columns: {sorted(missing)}"
        )

    n_timestamp = df["timestamp"].apply(_safe_len)
    n_x = df["x_position"].apply(_safe_len)
    n_y = df["y_position"].apply(_safe_len)

    valid = (
        (n_timestamp == n_x)
        & (n_timestamp == n_y)
        & (n_timestamp > 0)
    )

    trajectories = df.loc[
        valid,
        TRAJECTORY_COLUMNS,
    ].copy()

    trajectories["track_id"] = trajectories["_id"].apply(
        lambda value:
        value.get("$oid")
        if isinstance(value, dict) and "$oid" in value
        else str(value)
    )

    return trajectories


def prepare_trajectory(row):
    """
    Clean one trajectory while preserving alignment among timestamp,
    x-position, and y-position arrays.
    """
    t = np.asarray(row["timestamp"], dtype=np.float64)
    x = np.asarray(row["x_position"], dtype=np.float64)
    y = np.asarray(row["y_position"], dtype=np.float64)

    if not (len(t) == len(x) == len(y)):
        return None

    if len(t) == 0:
        return None

    valid = (
        np.isfinite(t)
        & np.isfinite(x)
        & np.isfinite(y)
    )

    t = t[valid]
    x = x[valid]
    y = y[valid]

    if len(t) < 2:
        return None

    order = np.argsort(t)

    t = t[order]
    x = x[order]
    y = y[order]

    # Match the notebook: retain the first occurrence of a duplicate
    # raw timestamp.
    _, unique_indices = np.unique(
        t,
        return_index=True,
    )

    unique_indices = np.sort(unique_indices)

    t = t[unique_indices]
    x = x[unique_indices]
    y = y[unique_indices]

    if len(t) < 2:
        return None

    return {
        "track_id": row["track_id"],
        "timestamp": t,
        "x": x,
        "y": y,
        "direction": int(row["direction"]),
        "length": float(row["length"]),
        "width": float(row["width"]),
        "coarse_vehicle_class": row["coarse_vehicle_class"],
        "fine_vehicle_class": row["fine_vehicle_class"],
    }


def get_global_time_range(trajectories):
    """Return the global minimum and maximum finite timestamps."""
    global_min_time = np.inf
    global_max_time = -np.inf

    for timestamps in trajectories["timestamp"]:
        t = np.asarray(
            timestamps,
            dtype=np.float64,
        )

        t = t[np.isfinite(t)]

        if len(t) == 0:
            continue

        global_min_time = min(
            global_min_time,
            t.min(),
        )

        global_max_time = max(
            global_max_time,
            t.max(),
        )

    if (
        not np.isfinite(global_min_time)
        or not np.isfinite(global_max_time)
    ):
        raise ValueError(
            "No finite timestamps were found."
        )

    return (
        float(global_min_time),
        float(global_max_time),
    )
