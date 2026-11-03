import numpy as np
import pandas as pd


# ============================================================
# Manually defined I-24 road segments
#
# Each segment is:
#   - one spatial unit in the traffic tensor
#   - one graph node
#
# These are the final 30 segments constructed in the original
# preprocessing notebook.
# ============================================================
# segment_id	original_segment_id	direction	segment_type	ramp_type	start_mm	end_mm	x1	y1	x2	y2
# 0	0	WB_62.8_62.4	WB	mainline	None	62.800	62.400	332228.027839	54.0	329968.103419	54.0
# 1	1	WB_62.4_62.2	WB	mainline	None	62.400	62.200	329968.103419	54.0	328838.141209	54.0
# 2	2	WB_62.2_61.6	WB	mainline	None	62.200	61.600	328838.141209	54.0	325448.254578	54.0
# 3	3	WB_61.6_61.0	WB	mainline	None	61.600	61.000	325448.254578	54.0	322058.367948	54.0
# 4	4	WB_61.0_60.6	WB	mainline	None	61.000	60.600	322058.367948	54.0	319798.443528	54.0
# 5	5	WB_60.6_60.2	WB	mainline	None	60.600	60.200	319798.443528	54.0	317538.519108	54.0
# 6	6	WB_60.2_60.0	WB	mainline	None	60.200	60.000	317538.519108	54.0	316408.556898	54.0
# 7	7	WB_60.0_59.6	WB	mainline	None	60.000	59.600	316408.556898	54.0	314148.632478	54.0
# 8	8	WB_59.6_59.4	WB	mainline	None	59.600	59.400	314148.632478	54.0	313018.670268	54.0
# 9	9	WB_59.4_59.0	WB	mainline	None	59.400	59.000	313018.670268	54.0	310758.745848	54.0
# 10	10	WB_59.0_58.8	WB	mainline	None	59.000	58.800	310758.745848	54.0	309628.783637	54.0
# 11	11	WB_OH_OFF	WB	ramp	OFF	62.520	62.520	330646.080745	60.0	330256.080745	90.0
# 12	12	WB_OH_ON	WB	ramp	ON	62.090	62.090	328586.661993	100.0	328116.661993	67.0
# 13	13	WB_HH_OFF	WB	ramp	OFF	60.300	60.300	318103.500213	65.0	317753.500213	88.0
# 14	14	WB_HH_ON	WB	ramp	ON	59.930	59.930	316393.070124	88.0	316013.070124	65.0
# 15	15	WB_BR_OFF	WB	ramp	OFF	59.660	59.660	314487.621141	65.0	314137.621141	83.0
# 16	16	WB_BR_ON	WB	ramp	ON	59.380	59.380	313105.674047	75.0	312955.674047	60.0
# 17	17	EB_59.4_60.0	EB	mainline	None	59.400	60.000	313018.670268	-55.0	316408.556898	-55.0
# 18	18	EB_60.0_60.4	EB	mainline	None	60.000	60.400	316408.556898	-55.0	318668.481318	-55.0
# 19	19	EB_60.4_60.8	EB	mainline	None	60.400	60.800	318668.481318	-55.0	320928.405738	-55.0
# 20	20	EB_60.8_61.2	EB	mainline	None	60.800	61.200	320928.405738	-55.0	323188.330158	-55.0
# 21	21	EB_61.2_61.6	EB	mainline	None	61.200	61.600	323188.330158	-55.0	325448.254578	-55.0
# 22	22	EB_61.6_62.2	EB	mainline	None	61.600	62.200	325448.254578	-55.0	328838.141209	-55.0
# 23	23	EB_62.2_62.8	EB	mainline	None	62.200	62.800	328838.141209	-55.0	332228.027839	-55.0
# 24	24	EB_BR_ON	EB	ramp	ON	59.660	59.660	314037.621141	-110.0	314287.621141	-75.0
# 25	25	EB_HH_OFF_A	EB	ramp	OFF	59.875	59.875	316052.330517	-75.0	316402.330517	-125.0
# 26	26	EB_HH_OFF_B	EB	ramp	OFF	60.220	60.220	317751.515329	-70.0	318051.515329	-95.0
# 27	27	EB_HH_ON	EB	ramp	ON	60.530	60.530	318802.956755	-105.0	319152.956755	-70.0
# 28	28	EB_OH_OFF	EB	ramp	OFF	62.080	62.080	328360.163883	-68.0	328590.163883	-82.0
# 29	29	EB_OH_ON	EB	ramp	ON	62.880	62.880	330680.012723	-90.0	331680.012723	-65.0


SEGMENTS = [
    # -------------------------
    # WB mainline
    # -------------------------
    (0, "WB_62.8_62.4", "WB", "mainline", None, 62.800, 62.400,
     332228.027839, 54.0, 329968.103419, 54.0),

    (1, "WB_62.4_62.2", "WB", "mainline", None, 62.400, 62.200,
     329968.103419, 54.0, 328838.141209, 54.0),

    (2, "WB_62.2_61.6", "WB", "mainline", None, 62.200, 61.600,
     328838.141209, 54.0, 325448.254578, 54.0),

    (3, "WB_61.6_61.0", "WB", "mainline", None, 61.600, 61.000,
     325448.254578, 54.0, 322058.367948, 54.0),

    (4, "WB_61.0_60.6", "WB", "mainline", None, 61.000, 60.600,
     322058.367948, 54.0, 319798.443528, 54.0),

    (5, "WB_60.6_60.2", "WB", "mainline", None, 60.600, 60.200,
     319798.443528, 54.0, 317538.519108, 54.0),

    (6, "WB_60.2_60.0", "WB", "mainline", None, 60.200, 60.000,
     317538.519108, 54.0, 316408.556898, 54.0),

    (7, "WB_60.0_59.6", "WB", "mainline", None, 60.000, 59.600,
     316408.556898, 54.0, 314148.632478, 54.0),

    (8, "WB_59.6_59.4", "WB", "mainline", None, 59.600, 59.400,
     314148.632478, 54.0, 313018.670268, 54.0),

    (9, "WB_59.4_59.0", "WB", "mainline", None, 59.400, 59.000,
     313018.670268, 54.0, 310758.745848, 54.0),

    (10, "WB_59.0_58.8", "WB", "mainline", None, 59.000, 58.800,
     310758.745848, 54.0, 309628.783637, 54.0),

    # -------------------------
    # WB ramps
    # -------------------------
    (11, "WB_OH_OFF", "WB", "ramp", "OFF", 62.520, 62.520,
     330646.080745, 60.0, 330256.080745, 90.0),

    (12, "WB_OH_ON", "WB", "ramp", "ON", 62.090, 62.090,
     328586.661993, 100.0, 328116.661993, 67.0),

    (13, "WB_HH_OFF", "WB", "ramp", "OFF", 60.300, 60.300,
     318103.500213, 65.0, 317753.500213, 88.0),

    (14, "WB_HH_ON", "WB", "ramp", "ON", 59.930, 59.930,
     316393.070124, 88.0, 316013.070124, 65.0),

    (15, "WB_BR_OFF", "WB", "ramp", "OFF", 59.660, 59.660,
     314487.621141, 65.0, 314137.621141, 83.0),

    (16, "WB_BR_ON", "WB", "ramp", "ON", 59.380, 59.380,
     313105.674047, 75.0, 312955.674047, 60.0),

    # -------------------------
    # EB mainline
    # -------------------------
    (17, "EB_59.4_60.0", "EB", "mainline", None, 59.400, 60.000,
     313018.670268, -55.0, 316408.556898, -55.0),

    (18, "EB_60.0_60.4", "EB", "mainline", None, 60.000, 60.400,
     316408.556898, -55.0, 318668.481318, -55.0),

    (19, "EB_60.4_60.8", "EB", "mainline", None, 60.400, 60.800,
     318668.481318, -55.0, 320928.405738, -55.0),

    (20, "EB_60.8_61.2", "EB", "mainline", None, 60.800, 61.200,
     320928.405738, -55.0, 323188.330158, -55.0),

    (21, "EB_61.2_61.6", "EB", "mainline", None, 61.200, 61.600,
     323188.330158, -55.0, 325448.254578, -55.0),

    (22, "EB_61.6_62.2", "EB", "mainline", None, 61.600, 62.200,
     325448.254578, -55.0, 328838.141209, -55.0),

    (23, "EB_62.2_62.8", "EB", "mainline", None, 62.200, 62.800,
     328838.141209, -55.0, 332228.027839, -55.0),

    # -------------------------
    # EB ramps
    # -------------------------
    (24, "EB_BR_ON", "EB", "ramp", "ON", 59.660, 59.660,
     314037.621141, -110.0, 314287.621141, -75.0),

    (25, "EB_HH_OFF_A", "EB", "ramp", "OFF", 59.875, 59.875,
     316052.330517, -75.0, 316402.330517, -125.0),

    (26, "EB_HH_OFF_B", "EB", "ramp", "OFF", 60.220, 60.220,
     317751.515329, -70.0, 318051.515329, -95.0),

    (27, "EB_HH_ON", "EB", "ramp", "ON", 60.530, 60.530,
     318802.956755, -105.0, 319152.956755, -70.0),

    (28, "EB_OH_OFF", "EB", "ramp", "OFF", 62.080, 62.080,
     328360.163883, -68.0, 328590.163883, -82.0),

    (29, "EB_OH_ON", "EB", "ramp", "ON", 62.880, 62.880,
     330680.012723, -90.0, 331680.012723, -65.0),
]


SEGMENT_COLUMNS = [
    "segment_id",
    "original_segment_id",
    "direction",
    "segment_type",
    "ramp_type",
    "start_mm",
    "end_mm",
    "x1",
    "y1",
    "x2",
    "y2",
]


# ============================================================
# Manually defined directed topology
#
# Segment 29 is isolated from the physical graph.
# It receives only its self-loop below.
# ============================================================

DIRECTED_EDGES = [
    # WB mainline
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 10),

    # WB ramps
    (0, 11),
    (12, 2),
    (5, 13),
    (14, 7),
    (7, 15),
    (16, 9),

    # EB mainline
    (17, 18),
    (18, 19),
    (19, 20),
    (20, 21),
    (21, 22),
    (22, 23),

    # EB ramps
    (24, 17),
    (17, 25),
    (18, 26),
    (27, 19),
    (22, 28),
]


def build_network_segments():
    """
    Return the manually defined 30 I-24 spatial segments.
    """

    segments = pd.DataFrame(
        SEGMENTS,
        columns=SEGMENT_COLUMNS,
    )

    expected_ids = np.arange(30)

    if not np.array_equal(
        segments["segment_id"].to_numpy(),
        expected_ids,
    ):
        raise ValueError(
            "I-24 segment IDs must be consecutive 0-29."
        )

    return segments


def build_node_metadata(segments):
    """
    Build standard node metadata.

    Each road segment is one graph node. The node coordinate
    is the midpoint of that road segment.

    lat/lon preserve the naming used by the original notebook;
    these are local trajectory coordinates, not geographic
    latitude/longitude.
    """

    nodes = pd.DataFrame({
        "node_id": (
            segments["segment_id"]
            .astype(int)
        ),

        "lat": (
            segments["y1"]
            + segments["y2"]
        ) / 2.0,

        "lon": (
            segments["x1"]
            + segments["x2"]
        ) / 2.0,
    })

    return nodes


def _point(row, endpoint):

    if endpoint == 1:
        return np.array(
            [
                row["x1"],
                row["y1"],
            ],
            dtype=float,
        )

    return np.array(
        [
            row["x2"],
            row["y2"],
        ],
        dtype=float,
    )


def _midpoint(row):

    return (
        _point(row, 1)
        + _point(row, 2)
    ) / 2.0


def _euclidean(p1, p2):

    return float(
        np.linalg.norm(
            np.asarray(p1)
            - np.asarray(p2)
        )
    )


def _closest_point_on_segment(
    point,
    segment_start,
    segment_end,
):

    point = np.asarray(
        point,
        dtype=float,
    )

    segment_start = np.asarray(
        segment_start,
        dtype=float,
    )

    segment_end = np.asarray(
        segment_end,
        dtype=float,
    )

    segment_vector = (
        segment_end
        - segment_start
    )

    length_squared = np.dot(
        segment_vector,
        segment_vector,
    )

    if length_squared == 0:
        return segment_start.copy()

    projection = np.dot(
        point - segment_start,
        segment_vector,
    ) / length_squared

    projection = np.clip(
        projection,
        0.0,
        1.0,
    )

    return (
        segment_start
        + projection * segment_vector
    )


def _ramp_connection(
    ramp,
    mainline,
):
    """
    Find which ramp endpoint is closest to the finite
    mainline segment and its corresponding connection point.
    """

    mainline_start = _point(
        mainline,
        1,
    )

    mainline_end = _point(
        mainline,
        2,
    )

    candidates = []

    for ramp_endpoint in [
        _point(ramp, 1),
        _point(ramp, 2),
    ]:

        mainline_connection = (
            _closest_point_on_segment(
                ramp_endpoint,
                mainline_start,
                mainline_end,
            )
        )

        gap = _euclidean(
            ramp_endpoint,
            mainline_connection,
        )

        candidates.append(
            (
                gap,
                ramp_endpoint,
                mainline_connection,
            )
        )

    return min(
        candidates,
        key=lambda x: x[0],
    )


def _edge_distance(
    from_segment,
    to_segment,
):
    """
    Calculate the graph-edge distance using the same
    mainline/ramp geometry principle as the notebook.
    """

    from_type = from_segment[
        "segment_type"
    ]

    to_type = to_segment[
        "segment_type"
    ]

    # Mainline -> mainline
    if (
        from_type == "mainline"
        and to_type == "mainline"
    ):
        return _euclidean(
            _midpoint(from_segment),
            _midpoint(to_segment),
        )

    # Mainline -> ramp
    if (
        from_type == "mainline"
        and to_type == "ramp"
    ):

        mainline = from_segment
        ramp = to_segment

    # Ramp -> mainline
    elif (
        from_type == "ramp"
        and to_type == "mainline"
    ):

        ramp = from_segment
        mainline = to_segment

    else:
        raise ValueError(
            "Ramp-to-ramp edges are not defined."
        )

    (
        gap,
        ramp_connection,
        mainline_connection,
    ) = _ramp_connection(
        ramp,
        mainline,
    )

    return (
        _euclidean(
            _midpoint(mainline),
            mainline_connection,
        )
        + gap
        + _euclidean(
            ramp_connection,
            _midpoint(ramp),
        )
    )


def build_adjacency(segments):
    """
    Build the manually specified directed segment graph.

    All 30 segments receive self-loops.
    Segment 29 therefore exists in the graph but has no
    physical connection to another segment.
    """

    segments_by_id = (
        segments
        .set_index("segment_id")
    )

    records = []

    # Physical graph edges
    for (
        from_id,
        to_id,
    ) in DIRECTED_EDGES:

        from_segment = (
            segments_by_id.loc[
                from_id
            ]
        )

        to_segment = (
            segments_by_id.loc[
                to_id
            ]
        )

        records.append({
            "from": from_id,
            "to": to_id,
            "distance": _edge_distance(
                from_segment,
                to_segment,
            ),
        })

    # Self-loops
    for segment_id in segments[
        "segment_id"
    ]:

        records.append({
            "from": int(segment_id),
            "to": int(segment_id),
            "distance": 0.0,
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

    return adjacency









