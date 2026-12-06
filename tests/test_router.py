import pytest
from src.router import route_question

@pytest.mark.parametrize("question,expected", [
    ("revenue by region", "sql"),
    ("forecast next 6 months", "forecasting"),
    ("predict next quarter sales", "forecasting"),
    ("correlation between price and freight", "statistics"),
    ("is the difference statistically significant?", "statistics"),
    ("A/B experiment conversion lift", "experiment"),
    ("plot sales by state", "visualization"),
])
def test_routes(question, expected):
    assert route_question(question).route == expected
