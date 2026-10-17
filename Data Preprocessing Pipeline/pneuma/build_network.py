import osmnx as ox
import pandas as pd


def load_osm_network(
    center_lat,
    center_lon,
    radius_m=1400,
):
    """
    Download the drivable OSM network surrounding the
    πNEUMA study area.
    """

    graph = ox.graph_from_point(
        (center_lat, center_lon),
        dist=radius_m,
        network_type="drive",
    )

    nodes, edges = ox.graph_to_gdfs(graph, nodes= True, edges=True)
    edges = edges[edges['geometry'].notnull()]
    # Important: make row positions explicit because the traffic
    # tensor uses integer road IDs.
    edges = edges.reset_index()


    print(f"Number of Edges for Pneuma: {len(edges)}")
    # edges["road_id"] = range(len(edges))
    
    return graph, nodes, edges


import pandas as pd
import geopandas as gpd


def build_segment_graph(edges, selected_road_ids):
    """
    Build a directed segment-level graph for the selected πNEUMA roads.

    Each selected road segment becomes one graph node.

    A directed graph edge i -> j is created when:
        - road segment i ends at the OSM node where
          road segment j begins.

    Self-loops i -> i are also included.

    Parameters
    ----------
    edges : GeoDataFrame
        OSM road-segment GeoDataFrame. It must contain:
        ['u', 'v', 'key', 'length', 'geometry', 'road_id'].

    selected_road_ids : array-like
        Original road IDs selected for the final traffic tensor.
        Their order MUST be the same as the tensor-column order.

    Returns
    -------
    nodes_df : DataFrame
        Mapping between benchmark node IDs and original road IDs,
        with spatial metadata.

    adjacency_df : DataFrame
        Directed graph in:
            from, to, distance
        format.
    """

    selected_road_ids = [int(x) for x in selected_road_ids]

    # --------------------------------------------------
    # 1. Select roads in EXACTLY the tensor-column order
    # --------------------------------------------------

    edge_lookup = edges.set_index("road_id", drop=False)

    missing = [
        rid for rid in selected_road_ids
        if rid not in edge_lookup.index
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} selected road IDs are missing "
            f"from the road network. Example: {missing[:5]}"
        )

    selected = edge_lookup.loc[selected_road_ids].copy()

    # Benchmark node IDs:
    # tensor column 0 -> node 0
    # tensor column 1 -> node 1
    # ...
    selected["node_id"] = range(len(selected))

    # --------------------------------------------------
    # 2. Create segment-to-segment directed edges
    # --------------------------------------------------

    graph_records = []

    # Make lookup:
    # OSM starting intersection -> outgoing segments
    outgoing = {}

    for row in selected.itertuples():
        outgoing.setdefault(row.u, []).append(row)

    for row_i in selected.itertuples():

        i = int(row_i.node_id)

        # -------------------------
        # Self-loop
        # -------------------------

        graph_records.append(
            {
                "from": i,
                "to": i,
                "distance": 0.0,
            }
        )

        # -------------------------
        # i -> j
        #
        # OSM edge i is:
        # u_i -> v_i
        #
        # A following edge j must:
        # v_i -> v_j
        # -------------------------

        for row_j in outgoing.get(row_i.v, []):

            j = int(row_j.node_id)

            if i == j:
                continue

            # Distance between segment centers:
            # 1/2 length(i) + 1/2 length(j)

            distance = (
                float(row_i.length)
                + float(row_j.length)
            ) / 2.0

            graph_records.append(
                {
                    "from": i,
                    "to": j,
                    "distance": distance,
                }
            )

    adjacency_df = pd.DataFrame(graph_records)

    # Remove any accidental duplicates
    adjacency_df = (
        adjacency_df
        .drop_duplicates(subset=["from", "to"])
        .sort_values(["from", "to"])
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 3. Node metadata
    # --------------------------------------------------

    nodes_df = build_node_metadata(selected)

    return nodes_df, adjacency_df


def build_node_metadata(selected_edges):
    """
    Build metadata for each segment-level graph node.

    Returns
    -------
    DataFrame with:
        node_id
        original_road_id
        osm_u
        osm_v
        osm_key
        lat
        lon
    """

    geo = gpd.GeoDataFrame(
        selected_edges.copy(),
        geometry="geometry",
        crs=selected_edges.crs,
    )

    # Convert to geographic coordinates for metadata
    geo = geo.to_crs("EPSG:4326")

    records = []

    for row in geo.itertuples():

        geometry = row.geometry

        # Obtain midpoint of the road geometry
        midpoint = geometry.interpolate(
            0.5,
            normalized=True,
        )

        records.append(
            {
                "node_id": int(row.node_id),
                "original_road_id": int(row.road_id),
                "osm_u": row.u,
                "osm_v": row.v,
                "osm_key": row.key,
                "lat": float(midpoint.y),
                "lon": float(midpoint.x),
            }
        )

    nodes_df = (
        pd.DataFrame(records)
        .sort_values("node_id")
        .reset_index(drop=True)
    )

    return nodes_df