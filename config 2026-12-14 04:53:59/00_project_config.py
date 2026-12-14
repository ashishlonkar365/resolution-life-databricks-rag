# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# config/00_project_config
dbutils.widgets.text("catalog_name", spark.catalog.currentCatalog(), "Catalog Name")
dbutils.widgets.text("env", "dev", "Environment")

CATALOG_NAME = dbutils.widgets.get("catalog_name")
ENV          = dbutils.widgets.get("env")

# Standardized Unity Catalog Paths
LANDING_VOLUME     = f"/Volumes/{CATALOG_NAME}/landing/raw_pdfs/"
CHECKPOINT_VOLUME  = f"/Volumes/{CATALOG_NAME}/bronze/checkpoints/"

# Standardized Medallion Table Names
BRONZE_RAW_TABLE   = f"{CATALOG_NAME}.bronze.raw_policy_pdfs"
SILVER_PARSED_TBL  = f"{CATALOG_NAME}.silver.parsed_policy_docs"
SILVER_MASKED_TBL  = f"{CATALOG_NAME}.silver.masked_policy_docs"
GOLD_CHUNKS_TBL    = f"{CATALOG_NAME}.gold.policy_chunks"

GOLD_EMBEDDINGS_TBL = f"{CATALOG_NAME}.gold.policy_chunk_embeddings"
VECTOR_ENDPOINT     = "resolution_life_vs_endpoint"
VECTOR_INDEX_NAME   = f"{CATALOG_NAME}.gold.policy_chunks_vs_index"

print(f"[{ENV.upper()}] Config loaded for catalog: {CATALOG_NAME}")
