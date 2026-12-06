import pandas as pd
from src.evaluation_compare import compare_results


def test_scalar_alias():
    assert compare_results(pd.DataFrame({'total_revenue': [12.5]}), pd.DataFrame({'value': [12.5]}))


def test_wrong_value():
    assert not compare_results(pd.DataFrame({'total': [13]}), pd.DataFrame({'value': [12.5]}))


def test_group_order_and_alias():
    expected = pd.DataFrame({'region': ['North', 'South'], 'value': [2., 5.]})
    actual = pd.DataFrame({'total': [5., 2.], 'area': ['South', 'North']})
    assert compare_results(actual, expected)
    actual['total'] = [2., 5.]
    assert not compare_results(actual, expected)


def test_duplicate_and_extra_rows():
    expected = pd.DataFrame({'region': ['North', 'South'], 'value': [2., 5.]})
    assert not compare_results(pd.DataFrame({'region': ['South', 'South'], 'value': [2., 5.]}), expected)
    assert not compare_results(pd.concat([expected, expected]), expected)


def test_null_and_wrong_shape():
    assert compare_results(pd.DataFrame({'metric': [None]}), pd.DataFrame({'value': [float('nan')]}))
    assert not compare_results(pd.DataFrame({'metric': [0]}), pd.DataFrame({'value': [float('nan')]}))
    assert not compare_results(pd.DataFrame({'metric': [1], 'extra': [1]}), pd.DataFrame({'value': [1]}))
