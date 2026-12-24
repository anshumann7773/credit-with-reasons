import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit.data import features
from credit.refused import make, play
from credit.report import approve, ks
from credit.scorecard import DIRECTION, Scorecard, WrongWay, better, cut, risk


@pytest.fixture(scope="module")
def sample():
    choose = np.random.default_rng(0)
    n = 8000
    x = pd.DataFrame({
        "late_now": choose.choice([0, 1, 2, 3], n, p=[0.75, 0.12, 0.1, 0.03]), "late_before": choose.integers(0, 6, n),
        "used": choose.uniform(0, 1.2, n), "paid": choose.lognormal(8, 1.2, n),
        "limit": choose.integers(1, 50, n) * 10_000}).astype(float)
    danger = (-2.6 + 0.9 * x.late_now + 0.25 * x.late_before + 0.8 * x.used - 0.4 * (np.log(x.paid) - 8)
              - 0.012 * x.limit / 10_000)
    return x, choose.random(n) < 1 / (1 + np.exp(-danger))


@pytest.fixture(scope="module")
def card(sample):
    return Scorecard().fit(*sample)


def test_the_points_are_the_whole_explanation(sample, card):
    lost = card.lost(sample[0])
    assert (card.start + lost.sum(axis=1) == card.score(sample[0])).all()
    assert (lost <= 0).all(axis=None) and (lost.max() == 0).all()


def test_more_of_a_bad_thing_never_helps(card):
    for name, points in card.points.items():
        steps = np.diff(points) * -DIRECTION[name]
        assert (steps > 0).all(), (name, points)


def test_the_score_means_a_risk(sample, card):
    x, bad = sample
    r = risk(card.score(x))
    assert r.mean() == pytest.approx(bad.mean(), abs=0.005)
    top = r > np.quantile(r, 0.8)
    assert bad[top].mean() == pytest.approx(r[top].mean(), abs=0.04)


def test_40_points_double_the_odds():
    odds = [(1 - r) / r for r in risk(np.array([560, 600, 640]))]
    assert odds == pytest.approx([10, 20, 40])


@pytest.mark.parametrize("direction", [1, -1])
def test_groups_go_one_way_and_are_not_tiny(direction):
    choose = np.random.default_rng(3)
    values = choose.normal(size=5000)
    bad = choose.random(5000) < 1 / (1 + np.exp(1 - direction * values + np.sin(4 * values)))
    borders = cut(values, bad, direction)
    group = np.searchsorted(borders, values, side="right")
    rate = np.bincount(group, bad) / np.bincount(group)
    assert len(borders) >= 2 and (np.diff(rate) * direction > 0).all()
    assert np.bincount(group).min() >= 0.03 * 5000


def test_a_fact_that_counts_the_wrong_way_is_refused():
    choose = np.random.default_rng(0)
    a = choose.normal(size=20_000)
    b = a + choose.normal(size=20_000) * 0.3                    # bad news alone, good news next to the other one
    bad = choose.random(20_000) < 1 / (1 + np.exp(1 - 3 * a + 1.5 * b))
    x = pd.DataFrame({"used": a, "late_now": b})
    with pytest.raises(WrongWay, match="late_now counts the wrong way"):
        Scorecard().fit(x, bad)
    assert list(make(x, bad).points) == ["used"]


def test_learning_only_from_approved_customers_makes_the_refused_look_safer(sample):
    x, bad = sample
    rows = {row["learned from"]: row for row in play(x, bad, np.arange(6000), np.arange(6000, 8000), 0)}
    gap = {name: abs(row["expected of refused"] - row["happened"]) for name, row in rows.items()}
    assert gap["everybody"] < 0.06 and gap["approved, and 1 of 10 refused"] < 0.1


def test_the_way_out_is_enough_and_no_larger_than_needed(sample, card):
    x, _ = sample
    cutoff = int(np.quantile(card.score(x), 0.4))
    refused = x[card.score(x) < cutoff].head(200)
    found = 0
    for _, customer in refused.iterrows():
        for name, border in better(card, customer, cutoff).items():
            found += 1
            below, at = (customer.to_frame().T.assign(**{name: value}) for value in (border - 1e-6, border))
            enough, too_little = (below, at) if DIRECTION[name] > 0 else (at, below)
            assert card.score(enough)[0] >= cutoff > card.score(too_little)[0]
    assert found > 50


def test_approved_customers_need_no_way_out(sample, card):
    x, _ = sample
    assert better(card, x.iloc[int(card.score(x).argmax())], 0) == {}


def test_ks_and_approvals():
    bad = np.array([False, False, True, True])
    assert ks(bad, np.array([0.1, 0.2, 0.3, 0.4])) == 1 and ks(bad, np.full(4, 0.5)) == 0
    assert approve(np.array([0.4, 0.1, 0.3, 0.2]), 0.5).tolist() == [False, True, False, True]


def test_features_only_look_at_what_the_customer_did():
    row = {"LIMIT_BAL": 100, "SEX": 1, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 30, "PAY_0": -2, "PAY_2": 2, "PAY_3": 0,
           "PAY_4": -1, "PAY_5": 1, "PAY_6": 0}
    row |= {f"BILL_AMT{n}": 50 for n in range(1, 7)} | {f"PAY_AMT{n}": 6 for n in range(1, 7)}
    other = row | {"SEX": 2, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 70}
    made = features(pd.DataFrame([row, other]))
    assert made.iloc[0].to_dict() == {"late_now": 0, "late_before": 2, "used": 0.5, "paid": 6, "limit": 100}
    assert made.iloc[0].equals(made.iloc[1])


def test_the_published_card_scores_like_the_page_says():
    page = json.loads((Path(__file__).parent.parent / "web" / "card.json").read_text())
    card = Scorecard(page["borders"], page["points"], page["start"])
    people = pd.DataFrame(page["customers"])
    assert (card.score(people[list(card.points)]) == people.score).all()
    assert roc_auc_score(people.bad, -people.score) > 0.7
