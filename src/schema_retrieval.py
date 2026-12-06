from __future__ import annotations

import os
import re
import pandas as pd

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: object) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(str(text).replace("_", " ")) if len(token) > 1}


def retrieve_schema_context(question: str, catalog: pd.DataFrame, top_k: int = 14, *, dense: bool | None = None) -> pd.DataFrame:
    """Retrieve relevant schema rows with lexical overlap scoring."""
    if catalog.empty:
        return catalog.copy()

    question_tokens = tokenize(question)
    scored = catalog.copy()

    def score(row) -> float:
        table_tokens = tokenize(row["table"])
        column_tokens = tokenize(row["column"])
        sample_tokens = tokenize(row.get("sample_values", ""))
        exact = 5.0 if str(row["column"]).lower() in question.lower() else 0.0
        return (
            exact
            + 3.0 * len(question_tokens & column_tokens)
            + 2.0 * len(question_tokens & table_tokens)
            + 0.2 * len(question_tokens & sample_tokens)
        )

    scored["retrieval_score"] = scored.apply(score, axis=1)
    # Character n-grams complement exact word overlap on messy column names.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    labels = (scored["table"].astype(str) + " " + scored["column"].astype(str)).str.replace("_", " ")
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform([question] + labels.tolist())
    scored["retrieval_score"] += 2 * cosine_similarity(vectors[:1], vectors[1:]).ravel()
    if dense is None:
        dense = os.getenv("SCHEMA_EMBEDDINGS", "0") == "1"
    if dense:
        from src.dense_schema import hybrid_scores
        scored["retrieval_score"] = hybrid_scores(
            question, scored, scored["retrieval_score"].to_numpy()
        )
    positive = scored[scored["retrieval_score"] > 0]
    if positive.empty:
        return scored.head(top_k).copy()
    return positive.sort_values(
        ["retrieval_score", "table", "column"], ascending=[False, True, True]
    ).head(top_k).copy()


def context_to_text(context: pd.DataFrame) -> str:
    lines = []
    for row in context.to_dict("records"):
        lines.append(
            f"- {row['table']}.{row['column']} "
            f"(dtype={row['dtype']}; missing={row['missing_pct']}%; "
            f"cardinality={row['cardinality']})"
        )
    return "\n".join(lines)


def join_context(catalog, selected):
    """Report candidate shared ID columns; this is not proof of a safe join."""
    tables = set(selected.table)
    candidates = catalog[catalog.column.str.endswith('_id')]
    lines = []
    approved = {('category_sales', 'category_key'), ('product_category', 'category_key')}
    available = set(zip(catalog.table, catalog.column))
    if approved <= available and tables.intersection({'category_sales', 'product_category'}):
        lines.append('Approved many-to-one join: category_sales.category_key = product_category.category_key; category key is unique on product_category.')
    for column, rows in candidates.groupby('column'):
        owners = sorted(set(rows.table))
        if len(owners) > 1 and tables.intersection(owners):
            lines.append(f"Candidate key {column}: {', '.join(owners)}; verify grain and uniqueness before joining.")
    return "\n".join(lines)
