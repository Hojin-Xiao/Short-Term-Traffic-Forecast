



# parse raw πNEUMA trajectory
#             ↓
# trajectory observations
#             ↓
# assign observations to road segments

import numpy as np
import pandas as pd
import geopandas as gpd

from shapely.geometry import Point
from tqdm import tqdm


TRAJECTORY_COLUMN = (
    "track_id; type; traveled_d; avg_speed; "
    "lat; lon; speed; lon_acc; lat_acc; time"
)


def parse_trajectory_row(raw_value):
    """
    Parse one πNEUMA trajectory row.

    Returns
    -------
    dict or None
    """

    if not isinstance(raw_value, str):
        return None

    parts = raw_value.split("; ")

    # πNEUMA rows may end with a trailing semicolon,
    # producing an empty final field.
    while parts and parts[-1].strip() == "":
        parts.pop()

    if len(parts) < 10:
        return None

    try:
        track_id = int(parts[0])
        vehicle_type = parts[1]
        traveled_distance = float(parts[2])
        average_speed = float(parts[3])

        trajectory_values = parts[4:]



        usable_length = (
            len(trajectory_values) // 6
        ) * 6

        trajectory_values = trajectory_values[
            :usable_length
        ]

        trajectory = np.asarray(
            trajectory_values,
            dtype=float
        ).reshape(-1, 6)

    except (ValueError, TypeError):
        return None

    return {
        "track_id": track_id,
        "type": vehicle_type,
        "traveled_d": traveled_distance,
        "avg_speed": average_speed,
        "trajectory": trajectory,
    }


def assign_trajectories_to_roads(
    trajectory_df,
    edges,
    trajectory_column=TRAJECTORY_COLUMN,
    metric_crs="EPSG:32618",
):
    """
    Convert πNEUMA trajectory observations into road-assigned observations.

    Each trajectory point is assigned to its nearest road segment.
    """

    edges_metric = edges.to_crs(metric_crs).copy()

    rows = []

    total = 0
    parse_failed = 0
    empty_trajectory = 0
    parsed = 0

    for raw_value in tqdm(
        trajectory_df[trajectory_column],
        desc="Mapping trajectories"
    ):
        
        total += 1

        vehicle = parse_trajectory_row(raw_value)



        if vehicle is None:
            parse_failed += 1

            # Show first failed example
            if parse_failed == 1:
                print("\nFIRST FAILED RAW VALUE:")
                print(repr(raw_value))
                print("Split length:", len(raw_value.strip().split("; ")))
            continue
        parsed += 1
        trajectory = vehicle["trajectory"]

        if len(trajectory) == 0:
            empty_trajectory += 1
            continue

        # πNEUMA trajectory format:
        # lat, lon, speed, lon_acc, lat_acc, time

        points = gpd.GeoSeries(
            [
                Point(float(point[1]), float(point[0]))
                for point in trajectory
            ],
            crs="EPSG:4326",
        ).to_crs(metric_crs)

        for j, point in enumerate(points):

            distances = edges_metric.geometry.distance(
                point
            )

            road_id = int(distances.idxmin())

            rows.append(
                {
                    "track_id": vehicle["track_id"],
                    "type": vehicle["type"],
                    "road_id": road_id,
                    "speed": float(trajectory[j, 2]),
                    "lon_acc": float(trajectory[j, 3]),
                    "lat_acc": float(trajectory[j, 4]),
                    "time": float(trajectory[j, 5]),
                }
            )

    print("\n--- Mapping diagnostics ---")
    print("Total rows:", total)
    print("Successfully parsed:", parsed)
    print("Parse failed:", parse_failed)
    print("Empty trajectories:", empty_trajectory)
    print("Mapped observations:", len(rows))

    return pd.DataFrame(rows)