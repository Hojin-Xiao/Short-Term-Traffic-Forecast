import numpy as np
import pandas as pd
from pyproj import Transformer

from .spatial_assignment import ROAD_SEGMENTS


def build_segment_graph(
    road_segments=ROAD_SEGMENTS,
):
    """
    Build the four-road interaction graph used by the
    existing inD preprocessing.
    """

    road_lengths = {}

    for road_id, road in road_segments.items():

        x1, y1 = road["start"]
        x2, y2 = road["end"]

        road_lengths[road_id] = float(
            np.hypot(
                x2 - x1,
                y2 - y1,
            )
        )

    rows = []

    road_ids = sorted(
        road_segments.keys()
    )

    for from_road in road_ids:

        for to_road in road_ids:

            if from_road == to_road:
                distance = 0.0

            else:
                distance = (
                    road_lengths[from_road]
                    + road_lengths[to_road]
                ) / 2.0

            rows.append(
                {
                    "from": from_road,
                    "to": to_road,
                    "distance": distance,
                }
            )

    return pd.DataFrame(rows)


def build_node_metadata(
    recording_meta,
    road_segments=ROAD_SEGMENTS,
):
    """
    Build one metadata row per road-segment node.
    """

    x_origin = float(
        recording_meta.iloc[0]["xUtmOrigin"]
    )
    y_origin = float(
        recording_meta.iloc[0]["yUtmOrigin"]
    )

    transformer = Transformer.from_crs(
        "EPSG:32632",
        "EPSG:4326",
        always_xy=True,
    )

    rows = []

    for road_id in sorted(road_segments.keys()):

        road = road_segments[road_id]

        x1, y1 = road["start"]
        x2, y2 = road["end"]

        # Midpoint in local inD coordinates
        local_x = (x1 + x2) / 2.0
        local_y = (y1 + y2) / 2.0

        # Convert local coordinates to UTM
        utm_x = x_origin + local_x
        utm_y = y_origin + local_y

        # Convert UTM -> lat/lon
        lon, lat = transformer.transform(
            utm_x,
            utm_y,
        )

        rows.append(
            {
                "node_id": int(road_id),
                "name": road["name"],
                "lat": float(lat),
                "lon": float(lon),
            }
        )

    nodes = pd.DataFrame(rows)

    return nodes