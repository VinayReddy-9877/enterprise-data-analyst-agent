import os
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from src.business_api import app


def main():
    # A temporary token is used only for this test process.
    token = secrets.token_hex(32)
    os.environ['ANALYST_API_TOKEN'] = token
    client = TestClient(app)
    assert client.get('/health').status_code == 200
    assert client.post('/query', json={'question': 'revenue'}).status_code == 401
    headers = {'X-API-Key': token}
    for question in ['revenue', 'revenue by category']:
        response = client.post('/query', json={'question': question}, headers=headers)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['kind'] == 'answer' and result['verification'] == 'matched', result
        print(question + ': ' + result['answer'])
    response = client.post('/query', json={'question': 'DROP TABLE order_fact'}, headers=headers)
    assert response.status_code == 200 and response.json()['kind'] == 'cannot_answer'
    print('5/5 API checks passed (local ASGI test client; no Gemini calls).')


if __name__ == '__main__':
    main()
