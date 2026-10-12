Uniform Data Preprocessing Pipeline: 
STBench/
│
├── preprocessing/
│   ├── common/
│   │   ├── tensor_builder.py
│   │   ├── temporal_aggregation.py
│   │   ├── graph_utils.py
│   │   ├── validation.py
│   │   └── io.py
│   │
│   ├── pneuma/
│   │   ├── preprocess.py
│   │   ├── spatial_assignment.py
│   │   ├── build_network.py
│   │   └── config.yaml
│   │
│   ├── ind/
│   │   ├── preprocess.py
│   │   ├── spatial_assignment.py
│   │   ├── build_network.py
│   │   └── config.yaml
│   │
│   ├── us101/
│   │   ├── preprocess.py
│   │   ├── spatial_assignment.py
│   │   ├── build_network.py
│   │   └── config.yaml
│   │
│   └── i24/
│       ├── preprocess.py
│       ├── spatial_assignment.py
│       ├── build_network.py
│       └── config.yaml
│
├── scripts/
│   └── preprocess.py       # optional convenient entry point
│
└── data/
    └── README.md           # download/setup instructions
