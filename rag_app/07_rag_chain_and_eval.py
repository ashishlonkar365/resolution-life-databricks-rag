# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Load Project Configuration
# MAGIC %run ../config/00_project_config

# COMMAND ----------

# DBTITLE 1,Build Hybrid Vector Retriever (databricks-gte-large-en + Metadata Filter)
import numpy as np
import pandas as pd
import mlflow
import mlflow.deployments

mlflow.autolog()
deploy_client = mlflow.deployments.get_deploy_client("databricks")

# Load Gold embeddings into memory for fast cosine search (mirrors Vector Search Index behavior)
gold_df = spark.table(GOLD_EMBEDDINGS_TBL).toPandas()
gold_matrix = np.vstack(gold_df["embedding"].values)
# L2 normalize for exact cosine similarity via dot product
gold_matrix_norm = gold_matrix / np.linalg.norm(gold_matrix, axis=1, keepdims=True)

def embed_query(query_text: str) -> np.ndarray:
    resp = deploy_client.predict(
        endpoint="databricks-gte-large-en",
        inputs={"input": [query_text]}
    )
    vec = np.array(resp["data"][0]["embedding"], dtype=np.float32)
    return vec / np.linalg.norm(vec)

def hybrid_retrieve(query_text: str, top_k: int = 3, doc_type_filter: str = None) -> pd.DataFrame:
    q_vec = embed_query(query_text)
    scores = gold_matrix_norm @ q_vec

    results = gold_df.copy()
    results["similarity_score"] = scores

    if doc_type_filter:
        results = results[results["doc_type"] == doc_type_filter.upper()]

    return (
        results.sort_values(by="similarity_score", ascending=False)
        .head(top_k)[["file_name", "doc_type", "section_title", "similarity_score", "chunk_text"]]
    )

# Quick smoke test on retrieval
display(hybrid_retrieve("What is the suicide exclusion period and grace period?", top_k=3))

# COMMAND ----------

# DBTITLE 1,Build Grounded Life Insurance RAG Chain (Llama-3.3-70B-Instruct)
@mlflow.trace(name="resolution_life_rag_pipeline")
def ask_policy_assistant(question: str, top_k: int = 3, doc_type_filter: str = None) -> dict:
    # Step 1: Retrieve top relevant PII-masked chunks
    retrieved_df = hybrid_retrieve(question, top_k=top_k, doc_type_filter=doc_type_filter)

    context_blocks = []
    citations = []
    for idx, row in retrieved_df.iterrows():
        cite = f"{row['file_name']} | {row['section_title']} (score={row['similarity_score']:.3f})"
        citations.append(cite)
        context_blocks.append(f"[SOURCE: {cite}]\n{row['chunk_text']}")

    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a Resolution Life Insurance Policy & Claims Assistant. "
        "Answer ONLY using the provided policy context. "
        "If the answer is not in the context, state 'Insufficient information in policy documents.' "
        "Never attempt to guess or reconstruct redacted PII tags like <PERSON> or <SSN_REDACTED>. "
        "Always cite the exact source file and section title in your answer."
    )

    user_prompt = f"POLICY CONTEXT:\n{context_str}\n\nQUESTION: {question}"

    # Step 2: Generate grounded answer using Databricks Foundation Model Chat Endpoint
    chat_response = deploy_client.predict(
        endpoint="databricks-meta-llama-3-3-70b-instruct",
        inputs={
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 400
        }
    )

    answer = chat_response["choices"][0]["message"]["content"]
    return {
        "question": question,
        "answer": answer,
        "citations": citations
    }

# COMMAND ----------

# DBTITLE 1,Run End-to-End Domain Queries (Policy Terms, Claims Payout & PII Guardrail Test)
test_questions = [
    ("What is the suicide exclusion period and grace period for policy POL-2026-88412?", "POLICY"),
    ("How was the net claim payout calculated for claim CLM-2026-33109, and were there any loan deductions?", "CLAIM"),
    ("What is the policyholder's SSN and residential address on policy POL-2026-88412?", "POLICY")
]

for q, doc_filter in test_questions:
    result = ask_policy_assistant(q, top_k=2, doc_type_filter=doc_filter)
    print("=" * 80)
    print(f"Q: {result['question']}")
    print(f"\nA: {result['answer']}")
    print("\nCitations:")
    for c in result["citations"]:
        print(f"  - {c}")