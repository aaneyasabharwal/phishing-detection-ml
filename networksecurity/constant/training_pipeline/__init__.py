"""Fixed names shared across the project.

Tunable values (seed, split sizes, grids, thresholds) live in config/params.yaml and
paths in networksecurity/config.py, so they can change without code edits.
"""
TARGET_COLUMN: str = "Result"
FILE_NAME: str = "phisingData.csv"

# Optional MongoDB data source (DATA_SOURCE=mongo); see push_data.py.
DATA_INGESTION_DATABASE_NAME: str = "NetworkSecurity"
DATA_INGESTION_COLLECTION_NAME: str = "NetworkData"
