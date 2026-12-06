# Enterprise Data Analyst Agent

**Author: K VINAY REDDY**

A business analytics application that converts natural-language questions into SQL and presents the results through an interactive Streamlit interface. It combines a PostgreSQL e-commerce warehouse, governed business metrics, independent result verification, Gemini-assisted SQL generation for uploaded datasets, and statistical analysis in Python.

**1,550,922 source records | 64 warehouse tables | 333 schema columns | 162 passing tests**

## Business Problem

E-commerce analysts work with orders, payments, products, customers, sellers and delivery records to track business performance. Answering questions about monthly sales, regional demand, delivery delays and product categories requires joining related tables and applying consistent metric definitions.

The objective is to let business users explore these metrics without writing SQL for every question, while giving analysts access to the underlying queries, data and calculation methods.

## Solution

The application provides a natural-language interface for business analysis, with two query paths:

- **Olist business analysis:** approved metric definitions and product-category joins generate SQL for PostgreSQL. Results are checked against independent pandas calculations before they are displayed.
- **Uploaded datasets:** CSV, Excel and Parquet files are registered in DuckDB. Gemini receives relevant schema and metric context, generates read-only SQL and summarizes the returned data.

The application also includes data quality profiling, manual SQL execution, correlation analysis, hypothesis testing, forecasting, experiment analysis and query audit logging.

## Application Screenshots

### Interface

![Data Analyst Copilot interface](screenshots/Interface.png)

### Business question and response

![Revenue analysis and supporting evidence](screenshots/Response.png)

### SQL and grounding context

![Generated SQL, metric definition and query results](screenshots/Response_1.png)

## System Architecture

```mermaid
flowchart TD
    U[User question] --> UI[Streamlit interface]
    UI --> R{Dataset type}
    API[FastAPI query endpoint] --> M

    R -->|Olist| M[YAML metrics and approved joins]
    M --> S[Compile SQL]
    S --> P[SQLGlot and PostgreSQL permissions]
    P --> PG[(PostgreSQL)]
    PG --> V{Compare results}
    REF[Independent pandas calculation] --> V
    V -->|Match| A[Verified business answer]
    V -->|Mismatch| W[Withhold answer]

    R -->|Uploaded files| C[Schema retrieval and metric context]
    C --> G[Gemini SQL generation]
    G --> D[SQLGlot validation]
    D --> DB[(DuckDB)]
    DB -->|Execution error| G
    DB --> N[Gemini result summary]

    A --> O[Answer, SQL, tables and charts]
    N --> O
    W --> O
    O --> L[Query audit log]
```

### Data pipeline

```mermaid
flowchart LR
    CSV[9 Olist CSV tables] --> ETL[Python and pandas]
    ETL --> F[Order fact]
    ETL --> CAT[Category sales and dimension]
    ETL --> SNAP[52 reporting snapshots]
    F --> PG[(PostgreSQL)]
    CAT --> PG
    SNAP --> PG
    ETL --> RAW[9 source tables]
    RAW --> PG
    ETL --> REF[Independent reference data]
```

### How the project works

| Step | Component | Implementation |
| --- | --- | --- |
| 1 | Data ingestion | Load the nine Olist source tables and prepare order-level and category-level datasets. |
| 2 | Data modeling | Aggregate items, payments and reviews before joining them at the order level to prevent duplicate amounts. |
| 3 | Question routing | Identify the active dataset and select the governed business path or the uploaded-data workflow. |
| 4 | Metric definitions | Use YAML definitions for revenue, order counts, delivery rates and review scores. |
| 5 | Schema retrieval | Rank relevant columns using lexical matching and character n-gram TF-IDF, with optional BGE embeddings and reciprocal rank fusion. Include candidate join keys in the schema context. |
| 6 | SQL generation | Compile approved SQL for Olist questions or use Gemini to generate DuckDB SQL for uploaded data. |
| 7 | SQL validation | Check the SQL syntax tree, permitted tables, read-only restrictions and execution limits. |
| 8 | Query execution | Execute SQL in PostgreSQL or DuckDB. The Gemini workflow includes a correction attempt after a SQL execution error. |
| 9 | Result verification | Compare governed PostgreSQL results with independent pandas calculations. Withhold unsupported questions or results that disagree. |
| 10 | Output | Present the answer, SQL, supporting data and suitable charts, and record the query in the audit log. |

FastAPI provides a separate token-protected endpoint for governed business queries. PostgreSQL access in the application is restricted to `order_fact`, `category_sales` and `product_category`. The retrieval benchmark searches the full 64-table schema.

## Dataset

Source: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

| Source table | Records |
| --- | ---: |
| Orders | 99,441 |
| Order items | 112,650 |
| Order payments | 103,886 |
| Order reviews | 99,224 |
| Customers | 99,441 |
| Sellers | 3,095 |
| Products | 32,951 |
| Geolocation | 1,000,163 |
| Category translation | 71 |
| **Total** | **1,550,922** |

### Warehouse design

| Table group | Count |
| --- | ---: |
| Source tables | 9 |
| Order-level fact table | 1 |
| Derived reporting snapshots | 52 |
| Category sales and product category tables | 2 |
| **Total** | **64** |

`order_fact` contains one row per order. `category_sales` contains category, state and month aggregates and joins to `product_category` through a unique category key. PostgreSQL indexes support regional and monthly queries.

## Business Analysis

| Metric | Result |
| --- | ---: |
| Total orders | 99,441 |
| Delivered orders | 96,478 |
| Delivered order value | R$15,419,773.75 |
| Orders eligible for delivery-rate calculation | 96,470 |
| Late deliveries | 7,826 |
| Late delivery rate | 8.11% |
| Average latest review score | 4.0864 / 5 |
| Highest-value product category | Health & Beauty |
| Health & Beauty delivered order value | R$1,412,089.53 |

Delivered order value (named `revenue` in the semantic layer) includes delivered item prices and freight in Brazilian reais. It is not accounting revenue or profit. The late delivery rate uses delivered orders with valid actual and estimated delivery dates.

### Join fan-out correction

Order items and payments both contain multiple records for some orders. Joining them directly repeats item amounts. Aggregating at the order level before joining removes this duplication.

| Calculation | Delivered order value |
| --- | ---: |
| Direct items-to-payments join | R$16,114,019.06 |
| Correct order-level aggregation | R$15,419,773.75 |
| Difference | R$694,245.31 |
| Overstatement relative to the correct value | **4.50%** |

## Application Workspaces

| Workspace | Function |
| --- | --- |
| Ask Copilot | Natural-language queries, explanations, evidence and SQL |
| Executive Dashboard | Order trends, KPIs and delivery-risk analysis |
| Data Quality | Missing values, duplicates and column profiling |
| SQL Lab | Manual SQL and read-only safety checks |
| Statistics | Pearson, Spearman and Kendall correlation; Welch's t-test |
| Forecasting | Holt-Winters exponential smoothing |
| Experiment | Two-proportion z-test for supplied conversion counts |
| Run History | Session query history |
| Saved Insights | Session-level saved answers and supporting SQL |
| Settings | Gemini and runtime configuration |

## Evaluation Results

Measured locally on Windows with Python 3.10.8 and PostgreSQL 18.4.

| Evaluation | Result |
| --- | ---: |
| Supported business metric questions | 108/108 |
| Unsupported questions correctly withheld | 12/12 |
| Incorrect answers returned in deterministic business suite | 0/120 |
| PostgreSQL metric checks | 108/108 |
| Multi-table category checks | 16/16 |
| PostgreSQL governance checks | 14/14 |
| Category governance checks | 6/6 |
| FastAPI checks | 5/5 |
| Automated tests | **162 passed** |
| Test suite duration | 13.23 seconds |
| Dependency check | No broken requirements |

The 120-question business benchmark includes 108 answerable and 12 unsupported cases. PostgreSQL evaluation reuses the 108 answerable cases. These results measure deterministic SQL and pandas calculations. The FastAPI checks use a local ASGI test client.

### Hybrid schema retrieval

The retrieval benchmark uses 20 questions across 64 tables and 333 schema columns. The dense model is `BAAI/bge-small-en-v1.5`, loaded locally through FastEmbed. Reciprocal rank fusion combines lexical and dense rankings.

| Metric | Lexical | Hybrid |
| --- | ---: | ---: |
| Mean Recall@14 | 90.0% | **92.5%** |
| All required columns retrieved | 85.0% | **90.0%** |
| MRR@14 | 0.8472 | 0.8288 |
| P95 latency | 263.30 ms | 1,512.54 ms |

Hybrid retrieval increased mean recall by 2.5 percentage points and complete column coverage by 5 percentage points. MRR decreased slightly and latency increased. The timing includes initial model loading.

### Gemini SQL smoke test

An offline comparison of saved Gemini-generated SQL results covered three business questions: revenue, delivered orders and average review score.

| Configuration | Matching SQL results |
| --- | ---: |
| Baseline full-schema prompting | 2/3 |
| Schema retrieval | 2/3 |
| Semantic layer | 3/3 |
| Self-correction configuration | 3/3 |

The semantic layer corrected the review-score calculation in this sample. The counts describe result matches on three questions, rather than full benchmark accuracy.

### Query performance

| Local evaluation | P95 latency |
| --- | ---: |
| SQLite business metrics | 113.56 ms |
| PostgreSQL business metrics | 313.05 ms |
| PostgreSQL category queries | 368.90 ms |

These timings cover deterministic evaluations without LLM calls.

## Data Governance

| Control | Implementation |
| --- | --- |
| Database access | Dedicated read-only PostgreSQL logins |
| Row-level security | Analyst access and South manager regional restrictions |
| Table restrictions | Whitelist of governed tables; raw schema access denied |
| SQL safety | SQLGlot validation blocks tested destructive and unauthorized queries |
| Execution limits | 15-second statement timeout, 3-second lock timeout, maximum 10,000 result rows in PostgreSQL |
| Verification | Independent pandas calculations for governed metrics and categories |
| API access | Token-protected query endpoint |
| Auditing | Local JSONL query log and session history |

All 20 database and category governance checks passed. The South manager scope contained 14,148 orders with zero outside-region rows in the business evaluation.

## Technology Stack

| Area | Tools |
| --- | --- |
| Programming and analysis | Python, pandas, NumPy |
| Data storage | PostgreSQL, DuckDB, SQLite (evaluation) |
| Database connection | Psycopg |
| AI | Gemini API, Pydantic structured outputs |
| Schema retrieval | Scikit-learn TF-IDF, FastEmbed, BGE-small, reciprocal rank fusion |
| Semantic layer and SQL | YAML, SQLGlot |
| Statistics and forecasting | SciPy, Statsmodels |
| Interface and visualization | Streamlit, Plotly |
| API | FastAPI, Uvicorn |
| Testing | Pytest |

## Repository Structure

```text
enterprise-data-analyst-agent/
├── app/                     # Streamlit application
├── config/                  # Metric definitions
├── src/                     # Warehouse, retrieval, SQL and analysis
├── scripts/                 # Warehouse loading and evaluation
├── evaluation/              # Evaluation questions
├── tests/                   # Automated tests
├── artifacts/               # Local evaluation outputs and audit logs
├── data/raw/olist/          # Local source CSV files
├── screenshots/             # Application screenshots
├── .env.example             # Environment configuration template
├── requirements.txt
├── requirements-advanced.txt
└── README.md
```

## Run Locally

### 1. Install dependencies

Run from the repository root using PowerShell with Python 3.10 and PostgreSQL installed.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-advanced.txt
```

### 2. Prepare the warehouse

Download the Olist dataset and extract the nine CSV files into `data/raw/olist/`. Create a dedicated database named `analyst_agent` using pgAdmin or psql. Copy `.env.example` to `.env` for a fresh setup and configure the local PostgreSQL host and port.

```powershell
python scripts/build_postgres.py
python scripts/add_category_tables.py
```

Enter the PostgreSQL administrator password when prompted. The loader creates the reader roles and stores their credentials locally in `.env`. Run these scripts only for a fresh warehouse, as they refuse to replace existing schemas or tables.

### 3. Launch the application

```powershell
streamlit run app/streamlit_app.py
```

Select **Use verified Olist demo**. Example questions:

- What is the total revenue?
- How many delivered orders are there?
- Show monthly revenue trends.
- Which product category has the highest revenue?
- What is the late delivery rate?

For Gemini-assisted analysis of uploaded datasets, configure `GEMINI_API_KEY` in `.env`. Set `SCHEMA_EMBEDDINGS=1` to enable hybrid retrieval in the uploaded-data workflow. The local embedding model downloads on first use.

### 4. Reproduce the evaluation

```powershell
python scripts/evaluate_business.py
python scripts/evaluate_postgres.py
python scripts/evaluate_categories.py
python scripts/evaluate_retrieval.py
python scripts/evaluate_api.py
python -m pytest -q
python -m pip check
```

These commands do not require Gemini API calls. Keep `.env`, raw datasets, local database files and private audit logs outside version control.
