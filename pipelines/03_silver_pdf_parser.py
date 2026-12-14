# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Load Project Configuration
# MAGIC %run ../config/00_project_config

# COMMAND ----------

# DBTITLE 1,Install PyMuPDF (pymupdf)
# MAGIC %pip install pymupdf -q

# COMMAND ----------

# DBTITLE 1,Define Resilient Page-Level PDF Parser UDF
import fitz  # PyMuPDF
from pyspark.sql.functions import udf, col, explode, current_timestamp, when, regexp_extract
from pyspark.sql.types import ArrayType, StructType, StructField, IntegerType, StringType

# Schema returned per PDF: list of pages + parse status
page_schema = StructType([
    StructField("page_number", IntegerType(), True),
    StructField("total_pages", IntegerType(), True),
    StructField("page_text", StringType(), True),
    StructField("parse_status", StringType(), True),
    StructField("error_message", StringType(), True)
])

@udf(returnType=ArrayType(page_schema))
def extract_pdf_pages_udf(pdf_bytes):
    if not pdf_bytes:
        return [(0, 0, "", "FAILED", "Empty binary content")]
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(doc)
        if total_pages == 0:
            return [(0, 0, "", "FAILED", "Zero pages in PDF")]
        
        pages = []
        for idx, page in enumerate(doc):
            # "text" preserves natural reading order cleanly
            text = page.get_text("text").strip()
            pages.append((idx + 1, total_pages, text, "SUCCESS", None))
        doc.close()
        return pages
    except Exception as e:
        return [(0, 0, "", "FAILED", str(e)[:250])]

# COMMAND ----------

# DBTITLE 1,Transform Bronze → Silver (parsed_policy_docs)
# 1. Read Bronze and deduplicate by SHA-256 hash (keeps earliest ingestion)
bronze_dedup_df = (
    spark.table(BRONZE_RAW_TABLE)
    .dropDuplicates(["file_sha256_hash"])
)

# 2. Extract document metadata from filename + parse PDF pages
parsed_df = (
    bronze_dedup_df
    .withColumn("file_name", regexp_extract(col("source_file_path"), r"([^/]+)$", 1))
    .withColumn(
        "doc_type",
        when(col("file_name").startswith("POL-"), "POLICY")
        .when(col("file_name").startswith("CLM-"), "CLAIM")
        .otherwise("OTHER")
    )
    .withColumn("pages", extract_pdf_pages_udf(col("raw_pdf_binary")))
    .withColumn("page_record", explode(col("pages")))
    .select(
        col("file_sha256_hash").alias("doc_id"),
        col("file_name"),
        col("source_file_path"),
        col("doc_type"),
        col("page_record.page_number").alias("page_number"),
        col("page_record.total_pages").alias("total_pages"),
        col("page_record.page_text").alias("raw_extracted_text"),
        col("page_record.parse_status").alias("parse_status"),
        col("page_record.error_message").alias("error_message"),
        current_timestamp().alias("parsed_at")
    )
)

# 3. Write to Silver Delta Table
(
    parsed_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_PARSED_TBL)
)

print(f"Silver parsing complete -> {SILVER_PARSED_TBL}")


# COMMAND ----------

# DBTITLE 1,Inspect Extracted Text & PII Exposure
display(
    spark.table(SILVER_PARSED_TBL)
    .select("file_name", "doc_type", "page_number", "parse_status", "raw_extracted_text")
)