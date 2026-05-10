# Feast Feature Store - Technical Reference

## Concepts explicitly required for OPPE 1 Phase 3

We queried the Context7 MCP (`/feast-dev/feast`) to fetch the most up-to-date Feast materialization & syntax commands to avoid deprecated training code.

### 1. Initialization
\`\`\`bash
feast init feature_repo
cd feature_repo
\`\`\`

### 2. Entity and Feature View Schema (`feature_repo/features.py`)
To map our stock rolling averages to Feast, we will need to define an Entity by the `stock_name` since each stock has its own volume/price windows.

\`\`\`python
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, String

# 1. Provide the data source (Our tracked CSV/Parquet from Phase 1)
stock_data = FileSource(
    path="../data/train.csv",  # or timestamped parquet
    timestamp_field="timestamp"
)

# 2. Define the Entity (Join Key = stock_name)
stock = Entity(name="stock", join_keys=["stock_name"])

# 3. Define the FeatureView
stock_rolling_stats_fv = FeatureView(
    name="stock_hourly_stats",
    entities=[stock],
    schema=[
        Field(name="rolling_avg_10", dtype=Float32),
        Field(name="volume_sum_10", dtype=Float32),
    ],
    ttl=timedelta(days=1),
    source=stock_data
)
\`\`\`

### 3. Apply and Materialize 
\`\`\`bash
# Apply changes to register with feature store
feast apply

# Materialize (load data into online store for serving)
feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")
\`\`\`
