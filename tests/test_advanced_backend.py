import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from src import business_api, dense_schema
from src.schema_retrieval import retrieve_schema_context


def test_fusion_prefers_agreement():
    scores = dense_schema.fuse_rankings([3, 2, 1], [3, 1, 2])
    assert scores.argmax() == 0


def test_fusion_rejects_different_lengths():
    with pytest.raises(ValueError):
        dense_schema.fuse_rankings([1, 2], [1])


def test_dense_retrieval_with_stub_model(monkeypatch):
    class Model:
        def query_embed(self, question):
            return iter([np.array([0., 1.])])
    monkeypatch.setattr(dense_schema, 'embedding_model', lambda: Model())
    monkeypatch.setattr(dense_schema, 'document_vectors', lambda labels: np.eye(2))
    catalog = pd.DataFrame({'table': ['orders', 'orders'], 'column': ['price', 'revenue'],
                            'dtype': ['float', 'float'], 'sample_values': ['', '']})
    result = retrieve_schema_context('revenue', catalog, top_k=1, dense=True)
    assert result.iloc[0].column == 'revenue'


def test_api_rejects_bad_token(monkeypatch):
    monkeypatch.setenv('ANALYST_API_TOKEN', 'a' * 32)
    with pytest.raises(HTTPException) as exc:
        business_api.authorize('wrong')
    assert exc.value.status_code == 401


def test_api_rejects_missing_configuration(monkeypatch):
    monkeypatch.setenv('ANALYST_API_TOKEN', '')
    with pytest.raises(HTTPException) as exc:
        business_api.authorize(None)
    assert exc.value.status_code == 503


def test_api_uses_governed_query(monkeypatch):
    monkeypatch.setenv('ANALYST_API_TOKEN', 'a' * 32)
    monkeypatch.setattr(business_api, 'query_business', lambda q: {'kind': 'answer', 'answer': q})
    assert business_api.query(business_api.Question(question='revenue'), 'a'*32)['answer'] == 'revenue'
