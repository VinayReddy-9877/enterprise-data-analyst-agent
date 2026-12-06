from __future__ import annotations

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure


def auto_chart(df: pd.DataFrame) -> Figure:
    if df.empty:
        raise ValueError("Cannot chart an empty result.")
    numeric = df.select_dtypes(include="number").columns.tolist()
    non_numeric = [column for column in df.columns if column not in numeric]

    if numeric and non_numeric:
        return px.bar(df.head(50), x=non_numeric[0], y=numeric[0])
    if len(numeric) >= 2:
        return px.scatter(df, x=numeric[0], y=numeric[1])
    if len(numeric) == 1:
        return px.histogram(df, x=numeric[0])
    return px.histogram(df.astype(str), x=df.columns[0])
