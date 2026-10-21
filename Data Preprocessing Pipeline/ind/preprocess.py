import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from preprocessing.common.tensor_builder import (
    build_vehicle_count_tensor,
)
from preprocessing.common.temporal_aggregation import (
    temporal_mean_aggregation,
)
from preprocessing.common.validation import (
    validate_processed_dataset,
)

from preprocessing.ind.trajectory_filter import (
    attach_vehicle_classes,
    keep_motor_vehicles,
    remove_stationary_vehicles,
)
from preprocessing.ind.spatial_assignment import (
    ROAD_SEGMENTS,
    assign_tracks_to_roads,
)
from preprocessing.ind.trajectory_correction import (
    correct_track_assignments,
)
from preprocessing.ind.build_network import (
    build_segment_graph,
    build_node_metadata,
)


def discover_recording_ids(data_dir):

    recording_ids = []

    for path in data_dir.glob("*_tracks.csv"):

        recording_id = (
            path.stem.replace("_tracks", "")
        )

        tracks_meta = (
            data_dir
            / f"{recording_id}_tracksMeta.csv"
        )

        recording_meta = (
            data_dir
            / f"{recording_id}_recordingMeta.csv"
        )

        if (
            tracks_meta.exists()
            and recording_meta.exists()
        ):
            recording_ids.append(
                recording_id
            )

    return sorted(
        recording_ids,
        key=int,
    )


def process_recording(
    recording_id,
    data_dir,
    target_location_id,
    frame_rate,
    aggregation_seconds,
    stationary_threshold,
    endpoint_window_size,
):

    recording_meta = pd.read_csv(
        data_dir
        / f"{recording_id}_recordingMeta.csv"
    )

    location_id = int(
        recording_meta.iloc[0]["locationId"]
    )

    # Ignore recordings from other locations
    if location_id != target_location_id:
        return None

    print(
        f"Processing recording {recording_id}"
    )

    tracks = pd.read_csv(
        data_dir
        / f"{recording_id}_tracks.csv"
    )

    tracks_meta = pd.read_csv(
        data_dir
        / f"{recording_id}_tracksMeta.csv"
    )

    # -----------------------------------------
    # Vehicle filtering
    # -----------------------------------------

    tracks = attach_vehicle_classes(
        tracks,
        tracks_meta,
    )

    tracks = keep_motor_vehicles(
        tracks
    )

    tracks = remove_stationary_vehicles(
        tracks,
        movement_threshold=stationary_threshold,
    )

    # -----------------------------------------
    # Spatial assignment
    # -----------------------------------------

    tracks = assign_tracks_to_roads(
        tracks,
        ROAD_SEGMENTS,
    )

    tracks = correct_track_assignments(
        tracks,
        endpoint_window_size,
    )

    # -----------------------------------------
    # Frame-level tensor
    # -----------------------------------------

    tensor = build_vehicle_count_tensor(
        observations=tracks,
        num_segments=len(ROAD_SEGMENTS),
        road_column="correctedRoadId",
        time_column="frame",
        frame_rate=None,
    )

    # -----------------------------------------
    # 4-second aggregation
    # -----------------------------------------

    tensor = temporal_mean_aggregation(
        tensor,
        frame_rate=frame_rate,
        interval_seconds=aggregation_seconds,
    )

    return tensor, recording_meta


def preprocess(config_path):

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as f:
        config = yaml.safe_load(f)

    data_dir = Path(
        config["raw_data"]["directory"]
    )

    output_dir = Path(
        config["output"]["directory"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    recording_ids = discover_recording_ids(
        data_dir
    )

    print(
        f"Found {len(recording_ids)} recordings."
    )

    tensors = []
    reference_meta = None
    used_recordings = []

    for recording_id in recording_ids:

        result = process_recording(
            recording_id=recording_id,
            data_dir=data_dir,
            target_location_id=(
                config["location"]["location_id"]
            ),
            frame_rate=(
                config["temporal"]["frame_rate"]
            ),
            aggregation_seconds=(
                config["temporal"][
                    "aggregation_seconds"
                ]
            ),
            stationary_threshold=(
                config["filtering"][
                    "stationary_movement_threshold"
                ]
            ),
            endpoint_window_size=(
                config["trajectory_correction"][
                    "endpoint_window_size"
                ]
            ),
        )

        if result is None:
            continue

        tensor, recording_meta = result

        tensors.append(tensor)
        used_recordings.append(recording_id)

        if reference_meta is None:
            reference_meta = recording_meta

    if not tensors:
        raise ValueError(
            "No matching inD recordings were processed."
        )

    # Combine all recordings from the selected location; Need to change here, since these recordings don't have temporal continuity
    traffic = np.concatenate(
        tensors,
        axis=0,
    )

    # Add feature dimension:
    # [T,N] -> [T,N,1]
    traffic = traffic[..., np.newaxis]

    adjacency = build_segment_graph(
        ROAD_SEGMENTS
    )

    nodes = build_node_metadata(
        reference_meta,
        ROAD_SEGMENTS,
    )
    print("traffic shape:", traffic.shape)
    print("nodes shape:", nodes.shape)
    print(nodes)
    print("adjacency shape:", adjacency.shape)
    print(adjacency.head())

    validate_processed_dataset(
        traffic=traffic,
        nodes=nodes,
        adjacency=adjacency,
    )

    np.savez_compressed(
        output_dir
        / config["output"]["traffic_file"],
        data=traffic.astype(np.float32),
    )

    adjacency.to_csv(
        output_dir
        / config["output"]["adjacency_file"],
        index=False,
    )

    nodes.to_csv(
        output_dir
        / config["output"]["nodes_file"],
        index=False,
    )

    metadata = {
        "dataset": "inD",
        "recordings": used_recordings,
        "num_recordings": len(
            used_recordings
        ),
        "num_nodes": traffic.shape[1],
        "num_features": traffic.shape[2],
        "frame_rate": config[
            "temporal"
        ]["frame_rate"],
        "aggregation_seconds": config[
            "temporal"
        ]["aggregation_seconds"],
        "feature": "average_vehicle_count",
    }

    with open(
        output_dir
        / config["output"]["metadata_file"],
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )

    print()
    print("Finished inD preprocessing.")
    print("Recordings used:", used_recordings)
    print("Final shape:", traffic.shape)


if __name__ == "__main__":

    preprocess(
        "preprocessing/ind/config.yaml"
    )