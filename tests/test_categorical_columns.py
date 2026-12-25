"""Categorical grouping columns give the same results as string columns.

R's data.table only returns groups that occur in the data. pandas 2 also
returns combinations of categories that never occur, unless told not to.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

import scoringutils_py as su

BY = ["model", "target_type"]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def as_categorical(df):
    # UMass-MechBayes only has deaths, so one of the 4 x 2 combinations is empty
    out = df.copy()
    for col in BY:
        out[col] = out[col].astype("category")
    return out


def assert_same(categorical, string):
    a, b = pd.DataFrame(categorical).copy(), pd.DataFrame(string).copy()
    for col in BY:
        a[col], b[col] = a[col].astype(str), b[col].astype(str)
    pd.testing.assert_frame_equal(a, b)


def test_score_and_summarise_scores():
    data = pd.DataFrame(su.example_quantile())
    scores = su.score(su.as_forecast_quantile(data))
    scores_cat = su.score(su.as_forecast_quantile(as_categorical(data)))
    assert_same(scores_cat, scores)
    res = su.summarise_scores(scores_cat, by=BY)
    assert len(res) == 7
    assert_same(res, su.summarise_scores(scores, by=BY))


def test_get_coverage():
    data = pd.DataFrame(su.example_quantile())
    res = su.get_coverage(su.as_forecast_quantile(as_categorical(data)), by=BY)
    assert_same(res, su.get_coverage(su.as_forecast_quantile(data), by=BY))


def test_get_pairwise_comparisons_after_filtering():
    scores = su.score(su.as_forecast_quantile(su.example_quantile()))
    scores_cat = as_categorical(scores)
    # the "Deaths" category stays in the dtype but has no rows left
    res = su.get_pairwise_comparisons(
        scores_cat[scores_cat.target_type == "Cases"], by="target_type"
    )
    expected = su.get_pairwise_comparisons(
        scores[scores.target_type == "Cases"], by="target_type"
    )
    assert_same(res, expected)


def test_sample_to_quantile():
    data = pd.DataFrame(su.example_sample_continuous())
    data = data[data.location == "DE"]
    res = su.as_forecast_quantile(su.as_forecast_sample(as_categorical(data)))
    assert_same(res, su.as_forecast_quantile(su.as_forecast_sample(data)))


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_get_duplicate_forecasts_counts():
    data = pd.DataFrame(su.example_quantile())
    data = pd.concat([data, data.iloc[1000:1003]], ignore_index=True)
    res = su.get_duplicate_forecasts(as_categorical(data), counts=True)
    assert (res["n_duplicates"] > 0).all()
    assert_same(res, su.get_duplicate_forecasts(data, counts=True))
