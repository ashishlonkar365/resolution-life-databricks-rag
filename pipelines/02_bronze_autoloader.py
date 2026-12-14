# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %run ../config/00_project_config

# COMMAND ----------

from pyspark.sql.functions import current_timestamp, col, sha2

# Define checkpoint path specifically for this Bronze stream
bronze_checkpoint_path = f"{CHECKPOINT_VOLUME}raw_policy_pdfs/"

# 1. Read raw PDFs incrementally using Auto Loader (Directory Listing mode)
raw_pdf_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "binaryFile")
    .option("pathGlobFilter", "*.pdf")
    .load(LANDING_VOLUME)
)

# 2. Enrich with ingestion audit metadata & SHA-256 content hash for deduplication
bronze_df = (
    raw_pdf_stream
    .select(
        col("path").alias("source_file_path"),
        col("modificationTime").alias("file_modified_at"),
        col("length").alias("file_size_bytes"),
        sha2(col("content"), 256).alias("file_sha256_hash"),
        col("content").alias("raw_pdf_binary"),
        current_timestamp().alias("ingested_at")
    )
)

# 3. Write to Bronze Delta Table using availableNow trigger
query = (
    bronze_df.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", bronze_checkpoint_path)
    .trigger(availableNow=True)
    .toTable(BRONZE_RAW_TABLE)
)

query.awaitTermination()
print(f"Bronze ingestion complete -> {BRONZE_RAW_TABLE}")


# COMMAND ----------

# Check ingested metadata (excluding heavy binary column in display)
display(
    spark.table(BRONZE_RAW_TABLE)
    .select("source_file_path", "file_size_bytes", "file_sha256_hash", "ingested_at")
)
