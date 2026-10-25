import numpy as np


ROAD_SEGMENTS = {
    0: {
        "name": "West road",
        "start": (10.0, -39.0),
        "end": (45.0, -30.0),
    },
    1: {
        "name": "East road",
        "start": (55.0, -29.0),
        "end": (98.0, -20.0),
    },
    2: {
        "name": "Northwest road",
        "start": (51.0, -27.0),
        "end": (32.0, -5.0),
    },
    3: {
        "name": "South road",
        "start": (47.0, -35.0),
        "end": (50.0, -45.0),
    },
}


def point_to_segment_distance(
    point_x,
    point_y,
    segment_start,
    segment_end,
):
    """
    Euclidean distance from a point to a finite line segment.
    """

    point = np.array(
        [point_x, point_y],
        dtype=float,
    )

    start = np.array(
        segment_start,
        dtype=float,
    )

    end = np.array(
        segment_end,
        dtype=float,
    )

    segment_vector = end - start

    segment_length_squared = np.dot(
        segment_vector,
        segment_vector,
    )

    if segment_length_squared == 0:
        return float(
            np.linalg.norm(point - start)
        )

    projection_fraction = (
        np.dot(
            point - start,
            segment_vector,
        )
        / segment_length_squared
    )

    projection_fraction = np.clip(
        projection_fraction,
        0.0,
        1.0,
    )

    closest_point = (
        start
        + projection_fraction
        * segment_vector
    )

    return float(
        np.linalg.norm(
            point - closest_point
        )
    )


def assign_point_to_closest_road(
    point_x,
    point_y,
    road_segments=ROAD_SEGMENTS,
):
    """
    Assign one trajectory point to its nearest road segment.
    """

    distances = {}

    for road_id, road_data in road_segments.items():

        distance = point_to_segment_distance(
            point_x,
            point_y,
            road_data["start"],
            road_data["end"],
        )

        distances[road_id] = distance

    closest_road_id = min(
        distances,
        key=distances.get,
    )

    return (
        closest_road_id,
        distances[closest_road_id],
        distances,
    )


def assign_tracks_to_roads(
    tracks,
    road_segments=ROAD_SEGMENTS,
):
    """
    Assign every trajectory observation to the nearest road.
    """

    tracks = tracks.copy()

    raw_road_ids = []
    closest_distances = []

    for row in tracks.itertuples(index=False):

        road_id, distance, _ = (
            assign_point_to_closest_road(
                point_x=row.xCenter,
                point_y=row.yCenter,
                road_segments=road_segments,
            )
        )

        raw_road_ids.append(road_id)
        closest_distances.append(distance)

    tracks["rawRoadId"] = raw_road_ids
    tracks["closestRoadDistance"] = (
        closest_distances
    )

    return tracks