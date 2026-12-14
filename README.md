# Resolution Life — Unstructured PDF to PII-Safe Enterprise RAG Pipeline (Databricks)

An end-to-end Medallion Lakehouse & Retrieval-Augmented Generation (RAG) pipeline built on **Databricks Unity Catalog** and **Serverless Compute** for processing life insurance policies and death claim notices with strict PII redaction and automated LLM-as-a-Judge quality gates.

## Architecture Overview
```text
[Unity Catalog Landing Volume: raw_pdfs]
   │  1. Auto Loader (cloudFiles / binaryFile + SHA-256 hash)
   ▼
[Bronze: bronze.raw_policy_pdfs]
   │  2. PyMuPDF Page-Level Extraction + Deduplication + Quarantine
   ▼
[Silver: silver.parsed_policy_docs]
   │  3. Hybrid Presidio NLP + Domain Regex PII Redaction (Volume-Cached)
   ▼
[Silver Governed: silver.masked_policy_docs]
   │  4. Section-Aware Semantic Chunking + Delta Change Data Feed (CDF)
   ▼
[Gold: gold.policy_chunks] ──► [Gold Vectors: gold.policy_chunk_embeddings (GTE-Large 1024-d)]
   │  5. Hybrid Metadata + Cosine Retrieval (Llama-3.3-70B-Instruct + MLflow Tracing)
   ▼
[Gold Audit Gate: gold.rag_eval_results (LLM-as-a-Judge + Deterministic PII Scanner)]
```

## Key Engineering Highlights
- **Incremental & Idempotent Ingestion:** Uses Databricks Auto Loader (`binaryFile`) with `trigger(availableNow=True)` and SHA-256 content hashing to prevent duplicate document processing.
- **Distributed PII Compliance:** Scales Microsoft Presidio across Spark partitions using `mapInPandas` with custom insurance recognizers (`US_SSN`, `US_BANK_ROUTING`, `DATE_OF_BIRTH`, `PERSON`, `LOCATION`), caching the spaCy model in a Unity Catalog Volume to eliminate worker internet dependencies.
- **Section-Aware Chunking & CDF:** Preserves policy clause boundaries (`COVERAGE SUMMARY`, `BENEFICIARY DESIGNATION`, `EXCLUSIONS`) and enables `delta.enableChangeDataFeed` for incremental Vector Search synchronization.
- **Automated Quality & Compliance Gate:** Final workflow task runs LLM-as-a-Judge (`Faithfulness`, `Relevance`) alongside deterministic regex PII leak verification before results are promoted.
