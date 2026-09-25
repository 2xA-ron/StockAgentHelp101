"""News queries must not match unrelated headlines for tickers that are ordinary words."""

import pytest

from src.data_collection.news_sentiment_collector import news_query


@pytest.mark.parametrize("symbol,name,expected", [
    ("YOU", "Clear Secure, Inc.", '"Clear Secure" YOU stock'),
    ("F", "Ford Motor Company", '"Ford Motor" F stock'),
    ("NVDA", "NVIDIA Corporation", '"NVIDIA" NVDA stock'),
    ("TGT", "Target Corporation", '"Target" TGT stock'),
    ("GS", "The Goldman Sachs Group, Inc.", '"Goldman Sachs" GS stock'),
    ("BRK-B", "Berkshire Hathaway Inc. Class B", '"Berkshire Hathaway B" BRK-B stock'),
])
def test_query_uses_the_quoted_company_name_and_ticker(symbol, name, expected):
    assert news_query(symbol, name) == expected


def test_without_a_name_the_ticker_is_quoted_never_bare():
    assert news_query("you") == '"YOU" stock'
    assert news_query("F", "") == '"F" stock' and news_query("F", "Inc.") == '"F" stock'


def test_long_names_are_trimmed_to_three_words():
    assert news_query("X", "Alpha Beta Gamma Delta Epsilon Inc") == '"Alpha Beta Gamma" X stock'
