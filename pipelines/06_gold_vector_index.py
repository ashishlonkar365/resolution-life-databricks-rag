# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Load Project Configuration
# MAGIC %run ../config/00_project_config

# COMMAND ----------

# DBTITLE 1,Install Databricks SDK & Fallback Embedding Library
# MAGIC %pip install databricks-sdk databricks-vectorsearch mlflow sentence-transformers -q

# COMMAND ----------

# DBTITLE 1,Generate Embeddings via Databricks Foundation Model API (with Local Fallback)
import numpy as np
from pyspark.sql.functions import col, current_timestamp
from pyspark.sql.types import ArrayType, FloatType

chunks_pdf = spark.table(GOLD_CHUNKS_TBL).toPandas()
texts = chunks_pdf["chunk_text"].tolist()

embedding_model_used = None
embeddings = []

# 1. Try Databricks Foundation Model API first (Enterprise Standard)
try:
    import mlflow.deployments
    client = mlflow.deployments.get_deploy_client("databricks")
    response = client.predict(
        endpoint="databricks-gte-large-en",
        inputs={"input": texts}
    )
    embeddings = [item["embedding"] for item in response["data"]]
    embedding_model_used = "databricks-gte-large-en (Foundation Model API)"
except Exception as e:
    print(f"Foundation Model API unavailable in Free Edition ({str(e)[:80]}...). Using local BGE/MiniLM fallback.")
    from sentence_transformers import SentenceTransformer
    local_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    embeddings = local_model.encode(texts, normalize_embeddings=True).tolist()
    embedding_model_used = "BAAI/bge-small-en-v1.5 (Local Fallback)"

chunks_pdf["embedding"] = embeddings
chunks_pdf["embedding_model"] = embedding_model_used
chunks_pdf["embedding_dim"] = len(embeddings[0])

print(f"Generated {len(embeddings)} embeddings (dim={len(embeddings[0])}) using: {embedding_model_used}")

# COMMAND ----------

# DBTITLE 1,Persist Embeddings to Gold Delta Table (gold.policy_chunk_embeddings)
gold_emb_df = (
    spark.createDataFrame(chunks_pdf)
    .withColumn("indexed_at", current_timestamp())
)

(
    gold_emb_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOLD_EMBEDDINGS_TBL)
)

spark.sql(f"ALTER TABLE {GOLD_EMBEDDINGS_TBL} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print(f"Gold embeddings saved -> {GOLD_EMBEDDINGS_TBL}")

# COMMAND ----------

# DBTITLE 1,Enterprise Vector Search Delta Sync Index (Auto-Detects Workspace Tier)
# Set to True when deploying to an Enterprise workspace with Vector Search enabled
ENABLE_MANAGED_VS = False

if ENABLE_MANAGED_VS:
    from databricks.vector_search.client import VectorSearchClient

    vsc = VectorSearchClient(disable_notice=True)

    # 1. Create Vector Search Endpoint if it doesn't exist
    existing_endpoints = [ep["name"] for ep in vsc.list_endpoints().get("endpoints", [])]
    if VECTOR_ENDPOINT not in existing_endpoints:
        vsc.create_endpoint_and_wait(name=VECTOR_ENDPOINT, endpoint_type="STANDARD")

    # 2. Create or sync Delta Sync Index using pre-computed embeddings
    if not vsc.index_exists(endpoint_name=VECTOR_ENDPOINT, index_name=VECTOR_INDEX_NAME):
        vsc.create_delta_sync_index_and_wait(
            endpoint_name=VECTOR_ENDPOINT,
            index_name=VECTOR_INDEX_NAME,
            source_table_name=GOLD_EMBEDDINGS_TBL,
            pipeline_type="TRIGGERED",
            primary_key="chunk_id",
            embedding_dimension=int(chunks_pdf["embedding_dim"].iloc[0]),
            embedding_vector_column="embedding"
        )
    else:
        vsc.get_index(endpoint_name=VECTOR_ENDPOINT, index_name=VECTOR_INDEX_NAME).sync()

    print(f"Enterprise Vector Search Index synced -> {VECTOR_INDEX_NAME}")
else:
    print("Managed Vector Search Endpoint provisioning skipped (ENABLE_MANAGED_VS=False).")
    print(f"Gold embeddings table '{GOLD_EMBEDDINGS_TBL}' is ready for Day 7 RAG retrieval!")


# COMMAND ----------

# DBTITLE 1,Verify Gold Embeddings Table
display(
    spark.table(GOLD_EMBEDDINGS_TBL)
    .select("file_name", "doc_type", "section_title", "embedding_model", "embedding_dim", "indexed_at")
)