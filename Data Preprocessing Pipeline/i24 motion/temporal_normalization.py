import numpy as np
import pandas as pd


def expand_to_centisecond_grid(
    assigned_observations,
    global_min_time,
    time_scale=100,
):
    """
    Convert irregular I-24 observations (~0.04/0.05 s apart)
    to a uniform 0.01-second grid.

    The latest observed road assignment remains active from
    frame_i through frame_(i+1)-1. This reproduces the logic
    of notebook cell 72, but returns ordinary observations so
    the common tensor_builder.py can perform the counting.
    """
    if assigned_observations.empty:
        raise ValueError(
            "Assigned observation table is empty."
        )

    records = []

    grouped = assigned_observations.groupby(
        "track_id",
        sort=False,
    )

    for track_id, group in grouped:
        group = (
            group
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        timestamps = group[
            "timestamp"
        ].to_numpy(
            dtype=np.float64
        )

        road_ids = group[
            "road_id"
        ].to_numpy(
            dtype=int
        )

        frame_ids = np.rint(
            (
                timestamps
                - global_min_time
            )
            * time_scale
        ).astype(np.int64)

        # Match notebook cell 72:
        # if multiple observations round to one centisecond,
        # retain the final observation in that row.
        if len(frame_ids) > 1:
            keep_last = np.r_[
                frame_ids[1:]
                != frame_ids[:-1],
                True,
            ]

            frame_ids = frame_ids[
                keep_last
            ]

            road_ids = road_ids[
                keep_last
            ]

        if len(frame_ids) == 0:
            continue

        for i in range(
            len(frame_ids) - 1
        ):
            start_frame = int(
                frame_ids[i]
            )

            end_frame = int(
                frame_ids[i + 1]
            )

            road_id = int(
                road_ids[i]
            )

            if end_frame <= start_frame:
                continue

            for frame in range(
                start_frame,
                end_frame,
            ):
                records.append({
                    "track_id": track_id,
                    "frame": frame,
                    "road_id": road_id,
                })

        # Include final observed frame exactly once.
        records.append({
            "track_id": track_id,
            "frame": int(
                frame_ids[-1]
            ),
            "road_id": int(
                road_ids[-1]
            ),
        })

    if not records:
        raise ValueError(
            "No centisecond observations "
            "were generated."
        )

    return pd.DataFrame.from_records(
        records
    )
