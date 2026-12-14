# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# config/00_project_config
dbutils.widgets.text("catalog_name", spark.catalog.currentCatalog(), "Catalog Name")
dbutils.widgets.text("env", "dev", "Environment")

CATALOG_NAME = dbutils.widgets.get("catalog_name").strip()
ENV          = dbutils.widgets.get("env").strip().lower()

# 1. Dynamic Environment-Prefixed Schemas (e.g., dev_bronze vs. prod_bronze)
LANDING_SCHEMA = f"{ENV}_landing"
BRONZE_SCHEMA  = f"{ENV}_bronze"
SILVER_SCHEMA  = f"{ENV}_silver"
GOLD_SCHEMA    = f"{ENV}_gold"

# 2. Isolated Unity Catalog Volumes per Environment
LANDING_VOLUME     = f"/Volumes/{CATALOG_NAME}/{LANDING_SCHEMA}/raw_pdfs/"
CHECKPOINT_VOLUME  = f"/Volumes/{CATALOG_NAME}/{BRONZE_SCHEMA}/checkpoints/"

# 3. Isolated Medallion Table Names per Environment
BRONZE_RAW_TABLE    = f"{CATALOG_NAME}.{BRONZE_SCHEMA}.raw_policy_pdfs"
SILVER_PARSED_TBL   = f"{CATALOG_NAME}.{SILVER_SCHEMA}.parsed_policy_docs"
SILVER_MASKED_TBL   = f"{CATALOG_NAME}.{SILVER_SCHEMA}.masked_policy_docs"
GOLD_CHUNKS_TBL     = f"{CATALOG_NAME}.{GOLD_SCHEMA}.policy_chunks"
GOLD_EMBEDDINGS_TBL = f"{CATALOG_NAME}.{GOLD_SCHEMA}.policy_chunk_embeddings"
GOLD_EVAL_TBL       = f"{CATALOG_NAME}.{GOLD_SCHEMA}.rag_eval_results"

# 4. Vector Search Naming (for Enterprise Tier)
VECTOR_ENDPOINT     = f"resolution_life_{ENV}_vs_endpoint"
VECTOR_INDEX_NAME   = f"{CATALOG_NAME}.{GOLD_SCHEMA}.policy_chunks_vs_index"

print(f"[{ENV.upper()}] Config loaded -> Catalog: {CATALOG_NAME} | Schemas: {LANDING_SCHEMA}, {BRONZE_SCHEMA}, {SILVER_SCHEMA}, {GOLD_SCHEMA}")
