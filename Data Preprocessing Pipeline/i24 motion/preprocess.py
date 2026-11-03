import json
from pathlib import Path

import numpy as np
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

from .build_network import (
    build_adjacency,
    build_network_segments,
    build_node_metadata,
)
from .spatial_assignment import (
    assign_observed_points,
)
from .temporal_normalization import (
    expand_to_centisecond_grid,
)
from .trajectory_parser import (
    clean_trajectory_table,
    get_global_time_range,
    load_raw_trajectories,
)

# Examine and put the data in the right place to run
def preprocess(config_path):

    # --------------------------------------------------------
    # 1. Load configuration
    # --------------------------------------------------------
    config_path = Path(config_path)

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    raw_json = Path(
        config["paths"]["raw_json"]
    )

    output_dir = Path(
        config["paths"]["output_dir"]
    )

    time_scale = int(
        config["preprocessing"]["time_scale"]
    )

    aggregation_seconds = int(
        config["preprocessing"]["aggregation_seconds"]
    )

    expected_num_segments = int(
        config["network"]["num_segments"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 2. Load and clean raw trajectories
    # --------------------------------------------------------
    raw_df = load_raw_trajectories(
        raw_json
    )

    trajectories = clean_trajectory_table(
        raw_df
    )

    # --------------------------------------------------------
    # 3. Build manually defined I-24 spatial segments
    #
    # Each road segment is one graph node and one traffic
    # tensor spatial unit.
    # --------------------------------------------------------
    segments = build_network_segments()

    if len(segments) != expected_num_segments:
        raise ValueError(
            f"Expected {expected_num_segments} "
            f"I-24 segments, got {len(segments)}."
        )

    # nodes.csv is metadata for those same segments.
    nodes = build_node_metadata(
        segments
    )

    # Directed connectivity between the segments.
    adjacency = build_adjacency(
        segments
    )

    # --------------------------------------------------------
    # 4. Assign trajectory observations to spatial segments
    # --------------------------------------------------------
    assigned = assign_observed_points(
        trajectories=trajectories,
        network_segments=segments,
    )

    # --------------------------------------------------------
    # 5. Obtain global recording time range
    # --------------------------------------------------------
    (
        global_min_time,
        global_max_time,
    ) = get_global_time_range(
        trajectories
    )

    # --------------------------------------------------------
    # 6. Normalize irregular ~0.04/0.05-second observations
    #    to a uniform 0.01-second grid
    # --------------------------------------------------------
    normalized = expand_to_centisecond_grid(
        assigned_observations=assigned,
        global_min_time=global_min_time,
        time_scale=time_scale,
    )

    # --------------------------------------------------------
    # 7. COMMON: build frame-level vehicle-count tensor
    #
    # Shape:
    #     (T_raw, 30)
    # --------------------------------------------------------
    traffic = build_vehicle_count_tensor(
        observations=normalized,
        num_segments=len(segments),
        road_column="road_id",
        time_column="frame",
        frame_rate=None,
    )
    print(f"The shape of the tensor: {traffic.shape}")

    # --------------------------------------------------------
    # 8. COMMON: aggregate to 8-second intervals
    #
    # 100 Hz × 8 seconds = 800 raw rows per interval.
    # --------------------------------------------------------
    traffic = temporal_mean_aggregation(
        tensor=traffic,
        frame_rate=time_scale,
        interval_seconds=aggregation_seconds,
    )

    # --------------------------------------------------------
    # 9. Standard benchmark shape: (T, N, C)
    # --------------------------------------------------------
    traffic = traffic[
        ...,
        np.newaxis,
    ].astype(
        np.float32
    )

    # --------------------------------------------------------
    # 10. COMMON validation
    # --------------------------------------------------------
    validate_processed_dataset(
        traffic=traffic,
        nodes=nodes,
        adjacency=adjacency,
    )

    # --------------------------------------------------------
    # 11. Save standardized outputs
    # --------------------------------------------------------
    np.savez_compressed(
        output_dir / "traffic.npz",
        traffic=traffic,
    )

    nodes.to_csv(
        output_dir / "nodes.csv",
        index=False,
    )

    adjacency.to_csv(
        output_dir / "adjacency.csv",
        index=False,
    )

    metadata = {
        "dataset": config["dataset"],
        "shape": list(traffic.shape),
        "num_segments": len(segments),
        "aggregation_seconds": (
            aggregation_seconds
        ),
        "normalization_seconds": (
            1.0 / time_scale
        ),
        "global_min_time": (
            global_min_time
        ),
        "global_max_time": (
            global_max_time
        ),
        "topology": (
            "manually constructed road-segment graph"
        ),
    }

    with (
        output_dir / "metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        "I-24 preprocessing complete: "
        f"traffic={traffic.shape}, "
        f"segments={len(segments)}, "
        f"edges={len(adjacency)}"
    )


if __name__ == "__main__":

    preprocess(
        "preprocessing/i24/config.yaml"
    )