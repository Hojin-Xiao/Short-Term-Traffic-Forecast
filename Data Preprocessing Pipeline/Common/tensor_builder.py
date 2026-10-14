import numpy as np
import pandas as pd


def build_vehicle_count_tensor(
    observations: pd.DataFrame,
    num_segments: int,
    frame_rate: int,
    road_column: str = "road_id",
    time_column: str = "time",
) -> np.ndarray:
    """
    Construct a frame-level vehicle-count tensor from mapped
    trajectory observations.

    Returns
    -------
    np.ndarray
        Shape (T, N), where:
            T = number of raw time steps
            N = number of road segments
    """

    if observations.empty:
        raise ValueError("Observation DataFrame is empty.")

    time_min = int(
        observations[time_column].min() * frame_rate
    )

    time_max = (
        int(observations[time_column].max() * frame_rate)
        + 1
    )

    num_timesteps = time_max - time_min

    tensor = np.zeros(
        (num_timesteps, num_segments),
        dtype=np.float32
    )

    for row in observations.itertuples(index=False):

        road_id = int(getattr(row, road_column))
        timestamp = float(getattr(row, time_column))

        t = int(timestamp * frame_rate) - time_min

        if 0 <= t < num_timesteps:
            tensor[t, road_id] += 1.0

    return tensor