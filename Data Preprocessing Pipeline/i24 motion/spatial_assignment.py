import numpy as np
import pandas as pd

from .trajectory_parser import prepare_trajectory


def map_points_to_closest_segments(
    x,
    y,
    candidate_segments,
):
    """
    Map trajectory points to the closest finite road segment,
    matching notebook cell 70.
    """
    px = np.asarray(
        x,
        dtype=np.float64,
    )[:, None]

    py = np.asarray(
        y,
        dtype=np.float64,
    )[:, None]

    x1 = candidate_segments[
        "x1"
    ].to_numpy(
        dtype=np.float64
    )[None, :]

    y1 = candidate_segments[
        "y1"
    ].to_numpy(
        dtype=np.float64
    )[None, :]

    x2 = candidate_segments[
        "x2"
    ].to_numpy(
        dtype=np.float64
    )[None, :]

    y2 = candidate_segments[
        "y2"
    ].to_numpy(
        dtype=np.float64
    )[None, :]

    dx = x2 - x1
    dy = y2 - y1

    segment_length_squared = (
        dx**2 + dy**2
    )

    segment_length_squared = np.where(
        segment_length_squared == 0,
        1e-12,
        segment_length_squared,
    )

    projection = (
        (px - x1) * dx
        + (py - y1) * dy
    ) / segment_length_squared

    projection = np.clip(
        projection,
        0.0,
        1.0,
    )

    closest_x = x1 + projection * dx
    closest_y = y1 + projection * dy

    distance_squared = (
        (px - closest_x) ** 2
        + (py - closest_y) ** 2
    )

    closest_candidate_index = np.argmin(
        distance_squared,
        axis=1,
    )

    candidate_ids = candidate_segments[
        "segment_id"
    ].to_numpy(
        dtype=int
    )

    return candidate_ids[
        closest_candidate_index
    ]


def assign_observed_points(
    trajectories,
    network_segments,
):
    """
    Map each cleaned raw trajectory observation to one of the
    direction-compatible I-24 road units.

    Returns one DataFrame row per observed trajectory point.
    """
    wb_segments = network_segments[
        network_segments["direction"] == "WB"
    ].copy()

    eb_segments = network_segments[
        network_segments["direction"] == "EB"
    ].copy()

    direction_segments = {
        -1: wb_segments,
         1: eb_segments,
    }

    records = []

    for _, row in trajectories.iterrows():
        trajectory = prepare_trajectory(row)

        if trajectory is None:
            continue

        direction = trajectory["direction"]

        if direction not in direction_segments:
            continue

        mapped_ids = (
            map_points_to_closest_segments(
                trajectory["x"],
                trajectory["y"],
                direction_segments[direction],
            )
        )

        for (
            timestamp,
            road_id,
        ) in zip(
            trajectory["timestamp"],
            mapped_ids,
        ):
            records.append({
                "track_id": (
                    trajectory["track_id"]
                ),
                "timestamp": float(timestamp),
                "road_id": int(road_id),
            })

    if not records:
        raise ValueError(
            "No I-24 observations could be "
            "assigned to road segments."
        )

    return pd.DataFrame(records)
