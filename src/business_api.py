import hmac
import os
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

app = FastAPI(title='Data Analyst Agent API')


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def authorize(token):
    load_dotenv()
    expected = os.getenv('ANALYST_API_TOKEN', '')
    if len(expected) < 32:
        raise HTTPException(503, 'Configure a local API token of at least 32 characters')
    if not hmac.compare_digest((token or '').encode(), expected.encode()):
        raise HTTPException(401, 'Invalid API token')


@lru_cache(maxsize=1)
def source_frames():
    from src.category_analysis import category_data
    from src.warehouse import load_sources, order_fact
    sources = load_sources()
    return order_fact(sources), category_data(sources)[2]


def query_business(question):
    import json
    from src.business import answer
    from src.category_analysis import answer_category, interpret_category
    from src.postgres_engine import PostgresEngine
    from src.warehouse import scoped_fact

    engine = PostgresEngine()
    try:
        fact, items = source_frames()
        if interpret_category(question) is not None:
            result = answer_category(question, items, engine.execute, engine.role)
        else:
            result = answer(question, scoped_fact(fact, engine.role), engine.execute)
        if 'result' in result:
            result['result'] = json.loads(result['result'].to_json(orient='records', date_format='iso'))
        return result
    finally:
        engine.close()


@app.get('/health')
def health():
    return {'status': 'running'}


@app.post('/query')
def query(body: Question, x_api_key: Optional[str] = Header(default=None)):
    authorize(x_api_key)
    try:
        return query_business(body.question)
    except Exception:
        # Do not disclose connection errors or server internals to clients.
        raise HTTPException(503, 'Business query failed; check local service configuration') from None
