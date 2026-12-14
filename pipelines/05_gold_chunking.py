# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %run ../config/00_project_config

# COMMAND ----------

import re
from pyspark.sql.functions import udf, col, explode, current_timestamp, concat_ws, sha2
from pyspark.sql.types import ArrayType, StructType, StructField, IntegerType, StringType

chunk_schema = StructType([
    StructField("chunk_index", IntegerType(), True),
    StructField("section_title", StringType(), True),
    StructField("chunk_text", StringType(), True),
    StructField("char_count", IntegerType(), True)
])

@udf(returnType=ArrayType(chunk_schema))
def semantic_section_chunker(masked_text, max_chunk_chars=450, overlap_chars=60):
    if not masked_text or not isinstance(masked_text, str):
        return []

    # Split on numbered policy section headers like "\n1. COVERAGE SUMMARY"
    section_pattern = r"(?=\n\d+\.\s+[A-Z][A-Z\s&/]+)"
    raw_sections = [s.strip() for s in re.split(section_pattern, masked_text) if s.strip()]

    chunks = []
    chunk_idx = 0

    for sec in raw_sections:
        lines = sec.splitlines()
        first_line = lines[0].strip()
        # Identify section heading if it starts with "1. " or is the document title
        if re.match(r"^\d+\.\s+[A-Z]", first_line) or chunk_idx == 0:
            section_title = first_line[:80]
        else:
            section_title = "GENERAL_CLAUSE"

        # If section fits cleanly inside max_chunk_chars, keep it whole
        if len(sec) <= max_chunk_chars:
            chunks.append((chunk_idx, section_title, sec, len(sec)))
            chunk_idx += 1
        else:
            # Sliding window split with overlap, prepending section_title for context
            start = 0
            while start < len(sec):
                end = start + max_chunk_chars
                sub_text = sec[start:end].strip()
                if start > 0 and not sub_text.startswith(section_title):
                    sub_text = f"[{section_title} - cont.] {sub_text}"
                chunks.append((chunk_idx, section_title, sub_text, len(sub_text)))
                chunk_idx += 1
                start += (max_chunk_chars - overlap_chars)

    return chunks

# COMMAND ----------

masked_df = spark.table(SILVER_MASKED_TBL)

chunked_df = (
    masked_df
    .withColumn("chunks_array", semantic_section_chunker(col("masked_text")))
    .withColumn("chunk_obj", explode(col("chunks_array")))
    .select(
        sha2(
            concat_ws("_", col("doc_id"), col("page_number"), col("chunk_obj.chunk_index")),
            256
        ).alias("chunk_id"),
        col("doc_id"),
        col("file_name"),
        col("doc_type"),
        col("page_number"),
        col("chunk_obj.chunk_index").alias("chunk_index"),
        col("chunk_obj.section_title").alias("section_title"),
        col("chunk_obj.chunk_text").alias("chunk_text"),
        col("chunk_obj.char_count").alias("char_count"),
        current_timestamp().alias("chunked_at")
    )
)

# Write to Gold Delta Table with Change Data Feed (CDF) enabled for Vector Search
(
    chunked_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .option("delta.enableChangeDataFeed", "true")
    .saveAsTable(GOLD_CHUNKS_TBL)
)

# Ensure CDF table property is explicitly set on existing/new table
spark.sql(f"ALTER TABLE {GOLD_CHUNKS_TBL} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

print(f"Gold semantic chunking complete (CDF enabled) -> {GOLD_CHUNKS_TBL}")

# COMMAND ----------

display(
    spark.table(GOLD_CHUNKS_TBL)
    .select("file_name", "doc_type", "chunk_index", "section_title", "char_count", "chunk_text")
    .orderBy("file_name", "chunk_index")
)