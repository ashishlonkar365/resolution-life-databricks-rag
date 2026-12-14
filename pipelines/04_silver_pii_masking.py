# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %run ../config/00_project_config

# COMMAND ----------

# MAGIC %pip install presidio-analyzer presidio-anonymizer spacy -q

# COMMAND ----------

import os
import spacy
from spacy.util import is_package

SPACY_MODEL_VOLUME_DIR = f"{CHECKPOINT_VOLUME}spacy_en_core_web_sm"

if not os.path.exists(SPACY_MODEL_VOLUME_DIR):
    if not is_package("en_core_web_sm"):
        spacy.cli.download("en_core_web_sm")
    nlp_tmp = spacy.load("en_core_web_sm")
    nlp_tmp.to_disk(SPACY_MODEL_VOLUME_DIR)
    print(f"Cached spaCy model to Volume -> {SPACY_MODEL_VOLUME_DIR}")
else:
    print(f"Using cached spaCy model from Volume -> {SPACY_MODEL_VOLUME_DIR}")


# COMMAND ----------

import pandas as pd
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from pyspark.sql.functions import col, current_timestamp

# Custom recognizers for Life Insurance & Banking domain
routing_recognizer = PatternRecognizer(
    supported_entity="US_BANK_ROUTING",
    patterns=[Pattern(name="routing_pattern", regex=r"\b\d{9}\b", score=0.75)],
    context=["routing", "debit", "account", "bank"]
)

ssn_strict_recognizer = PatternRecognizer(
    supported_entity="US_SSN",
    patterns=[Pattern(name="ssn_pattern", regex=r"\b\d{3}-\d{2}-\d{4}\b", score=0.95)]
)

dob_recognizer = PatternRecognizer(
    supported_entity="DATE_OF_BIRTH",
    patterns=[Pattern(name="dob_pattern", regex=r"\b(19|20)\d{2}-\d{2}-\d{2}\b", score=0.85)],
    context=["dob", "birth", "born"]
)

ENTITIES_TO_MASK = [
    "PERSON", "US_SSN", "PHONE_NUMBER", "EMAIL_ADDRESS",
    "US_BANK_ROUTING", "DATE_OF_BIRTH", "LOCATION"
]

OPERATOR_CONFIG = {
    "PERSON":          OperatorConfig("replace", {"new_value": "<PERSON>"}),
    "US_SSN":          OperatorConfig("replace", {"new_value": "<SSN_REDACTED>"}),
    "PHONE_NUMBER":    OperatorConfig("replace", {"new_value": "<PHONE_REDACTED>"}),
    "EMAIL_ADDRESS":   OperatorConfig("replace", {"new_value": "<EMAIL_REDACTED>"}),
    "US_BANK_ROUTING": OperatorConfig("replace", {"new_value": "<BANK_ROUTING_REDACTED>"}),
    "DATE_OF_BIRTH":   OperatorConfig("replace", {"new_value": "<DOB_REDACTED>"}),
    "LOCATION":        OperatorConfig("replace", {"new_value": "<ADDRESS_REDACTED>"})
}

def mask_pii_partition(iterator):
    # Load pre-cached spaCy model directly from Unity Catalog Volume (zero worker pip calls!)
    nlp_configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL_VOLUME_DIR}],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=nlp_configuration).create_engine()

    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    analyzer.registry.add_recognizer(routing_recognizer)
    analyzer.registry.add_recognizer(ssn_strict_recognizer)
    analyzer.registry.add_recognizer(dob_recognizer)
    anonymizer = AnonymizerEngine()

    for pdf in iterator:
        masked_texts = []
        pii_counts = []
        detected_types = []

        for text in pdf["raw_extracted_text"]:
            if not text or not isinstance(text, str):
                masked_texts.append("")
                pii_counts.append(0)
                detected_types.append("")
                continue

            results = analyzer.analyze(
                text=text,
                entities=ENTITIES_TO_MASK,
                language="en"
            )
            anonymized = anonymizer.anonymize(
                text=text,
                analyzer_results=results,
                operators=OPERATOR_CONFIG
            )
            masked_texts.append(anonymized.text)
            pii_counts.append(len(results))
            unique_entities = sorted(list({r.entity_type for r in results}))
            detected_types.append(", ".join(unique_entities))

        pdf["masked_text"] = masked_texts
        pdf["pii_entities_redacted_count"] = pii_counts
        pdf["pii_entity_types_found"] = detected_types
        yield pdf


# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, TimestampType

# Filter only successfully parsed pages
parsed_clean_df = spark.table(SILVER_PARSED_TBL).filter(col("parse_status") == "SUCCESS")

# Define output schema for mapInPandas
output_schema = parsed_clean_df.schema.add(
    StructField("masked_text", StringType(), True)
).add(
    StructField("pii_entities_redacted_count", IntegerType(), True)
).add(
    StructField("pii_entity_types_found", StringType(), True)
)

masked_df = (
    parsed_clean_df
    .mapInPandas(mask_pii_partition, schema=output_schema)
    .withColumn("masked_at", current_timestamp())
    .drop("raw_extracted_text")  # Drop raw PII column so downstream tables are strictly clean
)

(
    masked_df.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER_MASKED_TBL)
)

print(f"PII Masking complete -> {SILVER_MASKED_TBL}")

# COMMAND ----------

display(
    spark.table(SILVER_MASKED_TBL)
    .select("file_name", "doc_type", "pii_entities_redacted_count", "pii_entity_types_found", "masked_text")
)