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

from preprocessing.pneuma.spatial_assignment import (
    assign_trajectories_to_roads,
)

from preprocessing.pneuma.build_network import (
    load_osm_network,
    build_segment_graph,
)


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_used_roads(raw_tensors):
    """
    Determine roads appearing in every trajectory period.

    This reproduces the intersection-road strategy used
    in the current πNEUMA preprocessing notebook.
    """

    used_sets = []

    for tensor in raw_tensors:

        used = set(
            np.where(
                tensor.sum(axis=0) > 0
            )[0].tolist()
        )

        used_sets.append(used)

    if not used_sets:
        raise ValueError("No traffic tensors found.")

    intersection = set.intersection(*used_sets)

    return np.asarray(
        sorted(intersection),
        dtype=int,
    )


def preprocess(config_path):

    config = load_config(config_path)

    raw_dir = Path(
        config["raw_data"]["directory"]
    )

    output_dir = Path(
        config["output"]["directory"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 1. Road network
    # --------------------------------------------------

    _, _, edges = load_osm_network(
        center_lat=config["network"]["center_lat"],
        center_lon=config["network"]["center_lon"],
        radius_m=config["network"]["radius_m"],
    )

    # --------------------------------------------------
    # 2. Process each raw trajectory file
    # --------------------------------------------------

    raw_tensors = []

    for file_path in sorted(raw_dir.glob("*.csv")):

        print(f"Processing {file_path.name}")

        trajectory_df = pd.read_csv(
            file_path
        )

        observations = (
            assign_trajectories_to_roads(
                trajectory_df,
                edges,
                metric_crs=config["network"][
                    "metric_crs"
                ],
            )
        )

        print(observations)

        raw_tensor = (
            build_vehicle_count_tensor(
                observations=observations,
                num_segments=len(edges),
                road_column="road_id",
                time_column="time",
                frame_rate=config["temporal"][
                    "frame_rate"
                ],
            )
        )

        raw_tensors.append(raw_tensor)

    # --------------------------------------------------
    # 3. Determine common road set
    # --------------------------------------------------

    selected_road_ids = get_used_roads(
        raw_tensors
    )

    print(
        f"Selected {len(selected_road_ids)} "
        "road segments."
    )

    # --------------------------------------------------
    # 4. Restrict + aggregate each period
    # --------------------------------------------------

    processed_periods = []

    for raw_tensor in raw_tensors:

        tensor = raw_tensor[
            :,
            selected_road_ids
        ]

        tensor = temporal_mean_aggregation(
            tensor,
            frame_rate=config["temporal"][
                "frame_rate"
            ],
            interval_seconds=config[
                "temporal"
            ]["aggregation_seconds"],
        )

        processed_periods.append(tensor)

    # --------------------------------------------------
    # 5. Concatenate periods
    # --------------------------------------------------

    traffic = np.concatenate(
        processed_periods,
        axis=0
    )

    # Add feature dimension:
    # (T, N) -> (T, N, 1)

    traffic = traffic[..., np.newaxis]

    # --------------------------------------------------
    # 6. Graph
    # --------------------------------------------------

    nodes, adjacency = build_segment_graph(
        edges,
        selected_road_ids,
    )

    # --------------------------------------------------
    # 7. Validate
    # --------------------------------------------------

    validate_processed_dataset(
        traffic,
        nodes,
        adjacency,
    )

    # --------------------------------------------------
    # 8. Save
    # --------------------------------------------------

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

    print("Preprocessing complete.")
    print(f"Traffic tensor: {traffic.shape}")
    print(f"Nodes: {len(nodes)}")
    print(f"Edges: {len(adjacency)}")


if __name__ == "__main__":

    preprocess(
        "preprocessing/pneuma/config.yaml"
    )