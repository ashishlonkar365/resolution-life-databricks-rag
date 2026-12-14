# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %run ../config/00_project_config

# COMMAND ----------

# MAGIC %pip install reportlab -q

# COMMAND ----------

# Create Environment-Isolated Medallion Schemas
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{LANDING_SCHEMA} COMMENT '[{ENV.upper()}] Raw unstructured life insurance documents'")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{BRONZE_SCHEMA}  COMMENT '[{ENV.upper()}] Raw ingested binary files with metadata'")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{SILVER_SCHEMA}  COMMENT '[{ENV.upper()}] Parsed text and PII-masked policy records'")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.{GOLD_SCHEMA}    COMMENT '[{ENV.upper()}] Chunked documents & vectors for RAG'")

# Create Isolated Managed Volumes for files and streaming checkpoints
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG_NAME}.{LANDING_SCHEMA}.raw_pdfs")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG_NAME}.{BRONZE_SCHEMA}.checkpoints")

print(f"[{ENV.upper()}] Schemas and volumes verified in catalog: {CATALOG_NAME}")

# COMMAND ----------

import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sample_policies = [
    {
        "filename": "POL-2026-88412_TermLife.pdf",
        "title": "RESOLUTION LIFE - LEVEL TERM LIFE INSURANCE POLICY SCHEDULE",
        "lines": [
            "Policy Number: POL-2026-88412 | Issue Date: 2026-01-15 | Status: ACTIVE",
            "Policyholder Name: Rajesh Kumar Sharma",
            "Date of Birth: 1984-07-22 | SSN / Tax ID: 453-89-2190",
            "Email: rajesh.sharma84@example.com | Phone: +1-555-019-4821",
            "Residential Address: 742 Evergreen Terrace, Apt 4B, Hartford, CT 06103",
            "",
            "1. COVERAGE SUMMARY",
            "Plan Type: 20-Year Level Term Life | Face Amount: $750,000 USD",
            "Annual Premium: $1,140.00 | Payment Mode: Auto-Debit (Routing: 021000021)",
            "",
            "2. BENEFICIARY DESIGNATION",
            "Primary Beneficiary: Priya Sharma (Spouse) - 100% Share | DOB: 1987-03-11",
            "Contingent Beneficiary: Aarav Sharma (Son) - 100% Share | DOB: 2015-09-04",
            "",
            "3. UNDERWRITING & MEDICAL NOTES",
            "Underwriting Class: Preferred Non-Tobacco. Blood pressure 118/76.",
            "Declared History: Mild seasonal asthma controlled with albuterol inhaler.",
            "",
            "4. KEY EXCLUSIONS & SUICIDE CLAUSE",
            "Suicide Exclusion: If the insured dies by suicide within 2 years from the Issue Date,",
            "liability is limited to a refund of premiums paid without interest.",
            "Grace Period: A 31-day grace period is granted for each premium payment after the first."
        ]
    },
    {
        "filename": "POL-2026-90145_WholeLife.pdf",
        "title": "RESOLUTION LIFE - PARTICIPATING WHOLE LIFE POLICY CONTRACT",
        "lines": [
            "Policy Number: POL-2026-90145 | Issue Date: 2025-11-01 | Status: ACTIVE",
            "Policyholder Name: Emily Claire Vance",
            "Date of Birth: 1979-11-30 | SSN / Tax ID: 612-44-9901",
            "Email: emily.vance79@example.com | Phone: +1-555-832-7740",
            "Residential Address: 1208 Maplewood Drive, Austin, TX 78701",
            "",
            "1. COVERAGE & CASH VALUE DETAILS",
            "Plan Type: Whole Life Paid-Up at Age 65 | Death Benefit: $500,000 USD",
            "Guaranteed Cash Value (Year 5): $28,450.00 | Dividend Option: Paid-Up Additions",
            "",
            "2. BENEFICIARY DESIGNATION",
            "Primary Beneficiary: Marcus Vance (Spouse) - 70% Share | SSN: 612-88-3310",
            "Primary Beneficiary: The Vance Family Trust - 30% Share",
            "",
            "3. POLICY LOANS & SURRENDER PROVISIONS",
            "Policy Loan Rate: Fixed 5.0% annual interest. Unpaid loans reduce the death benefit.",
            "Accelerated Death Benefit Rider: Up to 50% of face amount payable upon diagnosis",
            "of a terminal illness with life expectancy of 12 months or less."
        ]
    },
    {
        "filename": "CLM-2026-33109_DeathClaimNotice.pdf",
        "title": "RESOLUTION LIFE - LIFE INSURANCE CLAIM & SETTLEMENT STATEMENT",
        "lines": [
            "Claim Reference: CLM-2026-33109 | Related Policy: POL-2019-44102",
            "Deceased Insured: Robert Arthur Pendelton | Date of Death: 2026-02-02",
            "Deceased SSN: 319-77-6543 | Cause of Death: Acute Myocardial Infarction",
            "",
            "1. CLAIMANT / BENEFICIARY VERIFICATION",
            "Claimant Name: Sarah Elizabeth Pendelton (Daughter)",
            "Claimant Phone: +1-555-409-1122 | Claimant SSN: 319-92-1104",
            "Settlement Bank Account: Ending in 8842 (Wire Transfer Authorized)",
            "",
            "2. BENEFIT CALCULATION",
            "Base Policy Death Benefit: $300,000.00",
            "Accrued Dividends & Interest: $4,215.50",
            "Less Outstanding Policy Loan Balance: -$12,500.00",
            "Net Claim Payout Approved: $291,715.50"
        ]
    }
]

for policy in sample_policies:
    file_path = os.path.join(LANDING_VOLUME, policy["filename"])
    c = canvas.Canvas(file_path, pagesize=letter)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 750, policy["title"])
    
    c.setFont("Helvetica", 10)
    y = 720
    for line in policy["lines"]:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    print(f"Created: {file_path}")


# COMMAND ----------

display(dbutils.fs.ls(LANDING_VOLUME))