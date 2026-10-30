import numpy as np
import pandas as pd
from shapely.geometry import LineString


# ============================================================
# Final manually selected I-24 road segments
#
# These correspond exactly to node IDs 0,...,8 used in the
# original preprocessing notebook.
#
# Coordinates are in EPSG:2229 (feet).
# ============================================================

SEGMENTS = [
    (
        0,
        "2097.10",
        [
            (6452725.342, 1871874.096),
            (6452684.130, 1871906.135),
            (6452646.260, 1871934.517),
            (6452608.128, 1871965.527),
            (6452559.213, 1872006.260),
            (6452546.436, 1872016.739),
            (6452514.352, 1872044.333),
            (6452482.268, 1872072.452),
            (6452427.568, 1872119.492),
            (6452367.871, 1872171.525),
        ],
    ),

    (
        1,
        "2097.20",
        [
            (6452367.871, 1872171.525),
            (6452296.983, 1872234.320),
            (6452229.923, 1872293.186),
            (6452188.635, 1872328.927),
            (6452141.916, 1872370.165),
            (6452049.872, 1872450.843),
        ],
    ),

    (
        2,
        "2117.00",
        [
            (6452355.896, 1872111.251),
            (6452316.923, 1872161.164),
            (6452259.370, 1872222.804),
            (6452201.438, 1872284.357),
            (6452129.565, 1872357.829),
            (6452101.202, 1872386.173),
            (6452058.694, 1872425.194),
            (6452041.208, 1872440.811),
        ],
    ),

    (
        3,
        "2163.11",
        [
            (6452041.208, 1872440.811),
            (6451988.749, 1872487.660),
            (6451935.051, 1872533.339),
            (6451935.051, 1872533.339),
            (6451884.133, 1872578.837),
            (6451879.615, 1872583.195),
        ],
    ),

    (
        4,
        "2163.12",
        [
            (6451879.615, 1872583.195),
            (6451776.262, 1872673.425),
            (6451683.660, 1872754.193),
        ],
    ),

    (
        5,
        "2163.13",
        [
            (6451683.660, 1872754.193),
            (6451573.738, 1872850.529),
            (6451486.261, 1872926.952),
            (6451466.011, 1872943.919),
        ],
    ),

    (
        6,
        "2163.20",
        [
            (6451466.011, 1872943.919),
            (6451393.943, 1873004.154),
            (6451351.728, 1873038.399),
            (6451300.223, 1873078.559),
            (6451278.259, 1873094.280),
            (6451272.028, 1873098.172),
            (6451262.370, 1873104.398),
            (6451243.989, 1873113.116),
        ],
    ),

    (
        7,
        "2180.10",
        [
            (6451475.243, 1872952.935),
            (6451452.917, 1872973.671),
            (6451421.088, 1873002.537),
            (6451372.677, 1873047.173),
            (6451283.971, 1873131.332),
        ],
    ),

    (
        8,
        "2180.20",
        [
            (6451283.971, 1873131.332),
            (6451214.162, 1873201.626),
            (6451146.865, 1873273.766),
            (6451075.718, 1873353.683),
        ],
    ),
]


# Directed physical topology from the notebook.
DIRECTED_EDGES = [
    (8, 7),
    (7, 5),
    (6, 5),
    (5, 4),
    (4, 3),
    (3, 1),
    (3, 2),
    (1, 0),
]


def build_network_segments():
    """
    Build the final nine manually selected I-24 road segments.
    """

    records = []

    for (
        segment_id,
        original_segment_id,
        coordinates,
    ) in SEGMENTS:

        geometry = LineString(
            coordinates
        )

        records.append({
            "segment_id": segment_id,
            "original_segment_id": (
                original_segment_id
            ),
            "geometry": geometry,
        })

    segments = pd.DataFrame(
        records
    )

    expected_ids = np.arange(
        len(segments)
    )

    if not np.array_equal(
        segments["segment_id"].to_numpy(),
        expected_ids,
    ):
        raise ValueError(
            "I-24 segment IDs must be "
            "consecutive starting from 0."
        )

    return segments


def build_node_metadata(segments):
    """
    Build nodes.csv.

    Each road segment is one graph node.

    Geographic node coordinates are the segment centroids
    transformed from EPSG:2229 to EPSG:4326.
    """

    import geopandas as gpd

    roads = gpd.GeoDataFrame(
        segments.copy(),
        geometry="geometry",
        crs="EPSG:2229",
    )

    # Calculate centroid in projected coordinates first.
    centroids = roads.geometry.centroid

    centroid_gdf = gpd.GeoDataFrame(
        {
            "node_id": (
                roads["segment_id"]
                .astype(int)
            ),
        },
        geometry=centroids,
        crs="EPSG:2229",
    )

    centroid_gdf = (
        centroid_gdf
        .to_crs("EPSG:4326")
    )

    nodes = pd.DataFrame({
        "node_id": (
            centroid_gdf["node_id"]
        ),
        "lat": (
            centroid_gdf.geometry.y
        ),
        "lon": (
            centroid_gdf.geometry.x
        ),
    })

    print(f"Metadata: {nodes}")

    return nodes


def build_adjacency(segments):
    """
    Build directed adjacency.

    Distance follows the original notebook:

        distance(i,j)
            = 0.5 * length(i)
            + 0.5 * length(j)

    Self-loop distance is 0.
    """

    segment_lengths = {
        int(row["segment_id"]): (
            float(row["geometry"].length)
        )
        for _, row in segments.iterrows()
    }

    records = []

    # Self-loops
    for segment_id in segments[
        "segment_id"
    ]:

        records.append({
            "from": int(segment_id),
            "to": int(segment_id),
            "distance": 0.0,
        })

    # Physical directed edges
    for (
        from_id,
        to_id,
    ) in DIRECTED_EDGES:

        distance = (
            0.5
            * segment_lengths[from_id]
            + 0.5
            * segment_lengths[to_id]
        )

        records.append({
            "from": from_id,
            "to": to_id,
            "distance": distance,
        })

    adjacency = pd.DataFrame(
        records
    )

    adjacency = (
        adjacency
        .sort_values(
            ["from", "to"]
        )
        .reset_index(drop=True)
    )
    print(f"Adj Matrix: {adjacency}")

    return adjacency