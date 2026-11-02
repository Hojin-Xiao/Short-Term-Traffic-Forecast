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
    assign_trajectory_file,
)


def preprocess(
    config_path,
):

    # --------------------------------------------------------
    # 1. Load configuration
    # --------------------------------------------------------
    config_path = Path(
        config_path
    )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(
            file
        )

    trajectory_files = [
        Path(path)
        for path in (
            config["paths"][
                "trajectory_files"
            ]
        )
    ]

    output_dir = Path(
        config["paths"][
            "output_dir"
        ]
    )

    frame_rate = int(
        config["preprocessing"][
            "frame_rate"
        ]
    )

    aggregation_seconds = int(
        config["preprocessing"][
            "aggregation_seconds"
        ]
    )

    expected_num_segments = int(
        config["network"][
            "num_segments"
        ]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 2. Fixed I-24 spatial network
    # --------------------------------------------------------
    segments = (
        build_network_segments()
    )

    if (
        len(segments)
        != expected_num_segments
    ):
        raise ValueError(
            f"Expected "
            f"{expected_num_segments} "
            f"segments, got "
            f"{len(segments)}."
        )

    nodes = build_node_metadata(
        segments
    )

    adjacency = build_adjacency(
        segments
    )

    # --------------------------------------------------------
    # 3. Process each 15-minute recording independently
    # --------------------------------------------------------
    traffic_parts = []

    recording_boundaries = []

    recording_metadata = []

    current_start = 0

    for trajectory_file in (
        trajectory_files
    ):

        # ----------------------------------------------------
        # 3a. Spatial assignment + path validation
        # ----------------------------------------------------
        (
            observations,
            file_metadata,
        ) = assign_trajectory_file(
            file_path=trajectory_file,
            segments=segments,
        )

        if observations.empty:
            raise ValueError(
                "No valid observations "
                f"were produced for "
                f"{trajectory_file}."
            )

        # ----------------------------------------------------
        # 3b. COMMON frame-level tensor construction
        #
        # Frame_ID is already an integer frame index, so
        # frame_rate=None here.
        # ----------------------------------------------------
        traffic = (
            build_vehicle_count_tensor(
                observations=observations,
                num_segments=len(
                    segments
                ),
                road_column="road_id",
                time_column="frame",
                frame_rate=None,
            )
        )

        # ----------------------------------------------------
        # 3c. COMMON temporal aggregation
        #
        # NGSIM:
        #   10 frames / second
        #
        # Benchmark:
        #   3-second mean
        # ----------------------------------------------------
        traffic = (
            temporal_mean_aggregation(
                tensor=traffic,
                frame_rate=frame_rate,
                interval_seconds=(
                    aggregation_seconds
                ),
            )
        )

        traffic = traffic.astype(
            np.float32
        )

        traffic_parts.append(
            traffic
        )

        # ----------------------------------------------------
        # 3d. Store boundaries AFTER aggregation
        # ----------------------------------------------------
        current_end = (
            current_start
            + traffic.shape[0]
        )

        recording_boundaries.append({
            "recording": (
                trajectory_file.name
            ),
            "start": int(
                current_start
            ),
            "end": int(
                current_end
            ),
        })

        recording_metadata.append({
            "recording": (
                trajectory_file.name
            ),
            "aggregated_steps": int(
                traffic.shape[0]
            ),
            **file_metadata,
        })

        current_start = (
            current_end
        )

    # --------------------------------------------------------
    # 4. Concatenate the three independently aggregated
    #    recordings
    # --------------------------------------------------------
    traffic = np.concatenate(
        traffic_parts,
        axis=0,
    )

    # Standard benchmark shape:
    #
    #     (T, N, C)
    #
    # where:
    #     N = 9 road segments
    #     C = 1 vehicle-count feature
    traffic = traffic[
        ...,
        np.newaxis,
    ].astype(
        np.float32
    )

    # --------------------------------------------------------
    # 5. COMMON validation
    # --------------------------------------------------------
    validate_processed_dataset(
        traffic=traffic,
        nodes=nodes,
        adjacency=adjacency,
    )

    # --------------------------------------------------------
    # 6. Save standardized outputs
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
        "dataset": (
            config["dataset"]
        ),

        "shape": list(
            traffic.shape
        ),

        "num_segments": int(
            len(segments)
        ),

        "frame_rate": (
            frame_rate
        ),

        "aggregation_seconds": (
            aggregation_seconds
        ),

        "feature": (
            "mean vehicle count"
        ),

        "recording_boundaries": (
            recording_boundaries
        ),

        "recordings": (
            recording_metadata
        ),

        "topology": (
            "9 manually selected "
            "I-24 road segments"
        ),
    }

    with (
        output_dir
        / "metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("NGSIM preprocessing complete")

    print(
        f"traffic: {traffic.shape}"
    )

    print(
        f"nodes: {len(nodes)}"
    )

    print(
        f"edges: {len(adjacency)}"
    )

    print(
        "recording boundaries:",
        recording_boundaries,
    )


if __name__ == "__main__":

    preprocess(
        "preprocessing/ngsim/config.yaml"
    )