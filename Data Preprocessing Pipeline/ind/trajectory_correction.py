import numpy as np
import pandas as pd


def collapse_consecutive_labels(labels):

    labels = list(labels)

    if len(labels) == 0:
        return []

    collapsed = [int(labels[0])]

    for label in labels[1:]:

        label = int(label)

        if label != collapsed[-1]:
            collapsed.append(label)

    return collapsed


def stable_endpoint_road(
    labels,
    side="start",
    window_size=10,
):

    labels = pd.Series(
        labels,
        dtype=int,
    )

    window_size = min(
        window_size,
        len(labels),
    )

    if side == "start":
        endpoint_window = labels.iloc[
            :window_size
        ]

    elif side == "end":
        endpoint_window = labels.iloc[
            -window_size:
        ]

    else:
        raise ValueError(
            "side must be 'start' or 'end'"
        )

    modes = endpoint_window.mode()

    if len(modes) > 0:
        return int(modes.iloc[0])

    if side == "start":
        return int(labels.iloc[0])

    return int(labels.iloc[-1])


def correct_multi_road_sequence(
    raw_labels,
    endpoint_window_size=10,
):
    """
    Restrict a crossing trajectory to at most two roads.
    """

    raw_labels = np.asarray(
        raw_labels,
        dtype=int,
    )

    corrected_labels = raw_labels.copy()

    if len(raw_labels) == 0:
        return corrected_labels

    collapsed_raw = collapse_consecutive_labels(
        raw_labels
    )

    if len(collapsed_raw) <= 2:
        return corrected_labels

    start_road = stable_endpoint_road(
        raw_labels,
        side="start",
        window_size=endpoint_window_size,
    )

    end_road = stable_endpoint_road(
        raw_labels,
        side="end",
        window_size=endpoint_window_size,
    )

    if start_road == end_road:
        corrected_labels[:] = start_road
        return corrected_labels

    start_positions = np.where(
        raw_labels == start_road
    )[0]

    end_positions = np.where(
        raw_labels == end_road
    )[0]

    if (
        len(start_positions) == 0
        or len(end_positions) == 0
    ):
        transition_index = (
            len(raw_labels) // 2
        )

    else:

        last_start_position = (
            start_positions.max()
        )

        later_end_positions = (
            end_positions[
                end_positions
                > last_start_position
            ]
        )

        if len(later_end_positions) > 0:

            first_end_position = (
                later_end_positions.min()
            )

            transition_index = int(
                np.ceil(
                    (
                        last_start_position
                        + first_end_position
                    )
                    / 2
                )
            )

        else:
            transition_index = (
                len(raw_labels) // 2
            )

    transition_index = int(
        np.clip(
            transition_index,
            1,
            len(raw_labels),
        )
    )

    corrected_labels[
        :transition_index
    ] = start_road

    corrected_labels[
        transition_index:
    ] = end_road

    return corrected_labels


def correct_track_assignments(
    tracks,
    endpoint_window_size=10,
):
    """
    Apply road-sequence correction independently to each vehicle.
    """

    tracks = tracks.copy()

    tracks["correctedRoadId"] = (
        tracks["rawRoadId"].astype(int)
    )

    number_corrected = 0

    for track_id, trajectory in tracks.groupby(
        "trackId",
        sort=False,
    ):

        trajectory = trajectory.sort_values(
            "frame"
        )

        raw_labels = (
            trajectory["rawRoadId"]
            .to_numpy(dtype=int)
        )

        corrected = correct_multi_road_sequence(
            raw_labels,
            endpoint_window_size,
        )

        if not np.array_equal(
            raw_labels,
            corrected,
        ):
            number_corrected += 1

        tracks.loc[
            trajectory.index,
            "correctedRoadId",
        ] = corrected

    tracks["correctedRoadId"] = (
        tracks["correctedRoadId"]
        .astype(int)
    )

    print(
        "Corrected vehicle trajectories:",
        number_corrected,
    )

    return tracks