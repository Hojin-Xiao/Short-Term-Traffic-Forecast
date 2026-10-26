import numpy as np
import pandas as pd


def attach_vehicle_classes(tracks, tracks_meta):
    """
    Attach the inD road-user class to every trajectory observation.
    """

    class_table = (
        tracks_meta[["trackId", "class"]]
        .drop_duplicates(subset="trackId")
    )

    return tracks.merge(
        class_table,
        on="trackId",
        how="left",
        validate="many_to_one",
    )


def keep_motor_vehicles(tracks):
    """
    Remove pedestrians and bicycles.
    """

    vehicle_class = (
        tracks["class"]
        .fillna("")
        .str.strip()
        .str.lower()
    )

    tracks = tracks[
        ~vehicle_class.isin(["pedestrian", "bicycle"])
    ].copy()

    required_columns = [
        "trackId",
        "frame",
        "xCenter",
        "yCenter",
        "class",
    ]

    missing = [
        column
        for column in required_columns
        if column not in tracks.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )

    tracks = (
        tracks
        .dropna(
            subset=[
                "trackId",
                "frame",
                "xCenter",
                "yCenter",
            ]
        )
        .sort_values(["trackId", "frame"])
        .reset_index(drop=True)
    )

    tracks["frame"] = tracks["frame"].astype(int)

    return tracks


def remove_stationary_vehicles(
    tracks,
    movement_threshold=1.0,
):
    """
    Remove tracks that remain essentially at the same location.

    A vehicle is removed when its maximum displacement from
    its first observed position is below movement_threshold.
    """

    keep_ids = []
    removed_ids = []

    for track_id, trajectory in tracks.groupby("trackId"):

        trajectory = trajectory.sort_values("frame")

        x = trajectory["xCenter"].to_numpy(dtype=float)
        y = trajectory["yCenter"].to_numpy(dtype=float)

        if len(trajectory) < 2:
            removed_ids.append(track_id)
            continue

        displacement = np.hypot(
            x - x[0],
            y - y[0],
        )

        max_displacement = float(
            displacement.max()
        )

        if max_displacement >= movement_threshold:
            keep_ids.append(track_id)
        else:
            removed_ids.append(track_id)

    filtered = tracks[
        tracks["trackId"].isin(keep_ids)
    ].copy()

    print(
        f"Removed stationary vehicles: "
        f"{len(removed_ids)}"
    )

    return filtered