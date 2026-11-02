import pandas as pd
from shapely.geometry import Point

from .build_network import DIRECTED_EDGES


VALID_EDGES = set(
    DIRECTED_EDGES
)


def _compress_path(
    road_ids,
):
    """
    Remove consecutive duplicate road IDs.

    Example:
        [8, 8, 8, 7, 7, 5]
    becomes:
        [8, 7, 5]
    """

    compressed = []

    for road_id in road_ids:

        if (
            not compressed
            or compressed[-1] != road_id
        ):
            compressed.append(
                road_id
            )

    return compressed


def _is_valid_path(
    path,
):
    """
    Check whether every transition in a compressed vehicle
    path belongs to the manually defined directed topology.
    """

    if len(path) <= 1:
        return True

    return all(
        (
            path[i],
            path[i + 1],
        ) in VALID_EDGES
        for i in range(
            len(path) - 1
        )
    )


def assign_trajectory_file(
    file_path,
    segments,
):
    """
    Map one 15-minute I-24 trajectory recording to the nine
    manually selected road segments.

    Returns
    -------
    observations : DataFrame
        Columns:
            Vehicle_ID
            frame
            road_id

        Only vehicles whose compressed road path is valid
        under the manually defined topology are retained.

    metadata : dict
        Basic valid/invalid vehicle counts.
    """

    trajectories = pd.read_csv(
        file_path
    )

    required_columns = {
        "Vehicle_ID",
        "Frame_ID",
        "Global_X",
        "Global_Y",
    }

    missing = (
        required_columns
        - set(trajectories.columns)
    )

    if missing:
        raise ValueError(
            "Trajectory file is missing "
            f"columns: {sorted(missing)}"
        )

    # Same deduplication used in the notebook.
    trajectories = (
        trajectories
        .drop_duplicates(
            subset=[
                "Vehicle_ID",
                "Frame_ID",
            ]
        )
        .sort_values(
            [
                "Vehicle_ID",
                "Frame_ID",
            ]
        )
    )

    road_geometries = {
        int(row["segment_id"]): (
            row["geometry"]
        )
        for _, row in segments.iterrows()
    }

    def nearest_road_id(
        x,
        y,
    ):

        point = Point(
            float(x),
            float(y),
        )

        return min(
            road_geometries,
            key=lambda road_id: (
                point.distance(
                    road_geometries[
                        road_id
                    ]
                )
            ),
        )

    valid_records = []

    valid_vehicle_count = 0
    invalid_vehicle_count = 0

    for (
        vehicle_id,
        vehicle_data,
    ) in trajectories.groupby(
        "Vehicle_ID",
        sort=False,
    ):

        vehicle_data = (
            vehicle_data
            .sort_values("Frame_ID")
        )

        mapped_records = []
        road_sequence = []

        for row in (
            vehicle_data
            .itertuples(index=False)
        ):

            road_id = nearest_road_id(
                row.Global_X,
                row.Global_Y,
            )

            mapped_records.append(
                (
                    vehicle_id,
                    int(row.Frame_ID),
                    road_id,
                )
            )

            road_sequence.append(
                road_id
            )

        compressed_path = (
            _compress_path(
                road_sequence
            )
        )

        if not _is_valid_path(
            compressed_path
        ):
            invalid_vehicle_count += 1
            continue

        valid_vehicle_count += 1

        valid_records.extend(
            mapped_records
        )

    observations = pd.DataFrame(
        valid_records,
        columns=[
            "Vehicle_ID",
            "frame",
            "road_id",
        ],
    )

    metadata = {
        "valid_vehicles": (
            valid_vehicle_count
        ),
        "invalid_vehicles_removed": (
            invalid_vehicle_count
        ),
    }

    return (
        observations,
        metadata,
    )