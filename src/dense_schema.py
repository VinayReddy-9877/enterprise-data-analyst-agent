from functools import lru_cache

import numpy as np
import pandas as pd

MODEL = 'BAAI/bge-small-en-v1.5'


@lru_cache(maxsize=1)
def embedding_model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL)


@lru_cache(maxsize=4)
def document_vectors(labels):
    return np.asarray(list(embedding_model().embed(list(labels))), dtype=float)


def fuse_rankings(lexical, dense):
    """Combine rankings with reciprocal rank fusion."""
    lexical, dense = np.asarray(lexical), np.asarray(dense)
    if lexical.shape != dense.shape or lexical.ndim != 1:
        raise ValueError('Score arrays must have the same one-dimensional shape')
    scores = np.zeros(len(lexical))
    for values in (lexical, dense):
        order = np.argsort(-values, kind='stable')
        scores[order] += 1 / (60 + np.arange(1, len(order) + 1))
    return scores


def hybrid_scores(question, catalog, lexical):
    # Embed schema names and types, never sample data values.
    labels = tuple(
        f'{table} {column} {dtype}'.replace('_', ' ')
        for table, column, dtype in zip(catalog.table, catalog.column, catalog.dtype)
    )
    vectors = document_vectors(labels)
    query = np.asarray(next(iter(embedding_model().query_embed(question))), dtype=float)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    similarities = np.divide(vectors @ query, norms, out=np.zeros(len(vectors)), where=norms != 0)
    return fuse_rankings(lexical, similarities)
