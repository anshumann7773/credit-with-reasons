"""A bank only sees how approved customers pay. What does its next card learn from that?

    python -m credit.refused     # writes results/refused.json

Here we know what everybody did, so we can play it through. A first card, made from 2,000 customers, approves the best
60%. The next card is made in three ways:

- from everybody, which no bank can do
- from the approved customers only
- from the approved customers and 1 of 10 refused ones, who got a card on purpose and count ten times
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit.data import features, load
from credit.scorecard import Scorecard, WrongWay, risk

FIRST, APPROVED, TRIED = 2000, 0.6, 0.1
ROUNDS = 4


def make(x: pd.DataFrame, bad: np.ndarray) -> Scorecard:
    """A card, without the facts that count the wrong way in this sample."""
    try:
        return Scorecard().fit(x, bad)
    except WrongWay as error:
        return make(x.drop(columns=error.fact), bad)


def play(x: pd.DataFrame, bad: np.ndarray, past: np.ndarray, new: np.ndarray, seed: int) -> list[dict]:
    choose = np.random.default_rng(seed)
    past = choose.permutation(past)
    first, later = past[:FIRST], past[FIRST:]
    old = make(x.iloc[first], bad[first])
    border = np.quantile(old.score(x.iloc[later]), 1 - APPROVED)
    yes = old.score(x.iloc[later]) >= border
    tried = ~yes & (choose.random(len(later)) < TRIED)
    would_refuse = old.score(x.iloc[new]) < border
    rows = []
    for name, learn in {"everybody": later, "approved only": later[yes],
                        "approved, and 1 of 10 refused": np.append(later[yes], np.repeat(later[tried], 10))}.items():
        card = make(x.iloc[learn], bad[learn])
        r = risk(card.score(x.iloc[new]))
        rows.append({"learned from": name, "facts left out": x.shape[1] - len(card.points),
                     "auc": roc_auc_score(bad[new], r), "expected of refused": r[would_refuse].mean(),
                     "happened": bad[new][would_refuse].mean()})
    return rows


def main() -> None:
    customers = load()
    x, bad, rows = features(customers), customers.DEFAULT.to_numpy(), []
    for seed in range(ROUNDS):
        for past, new in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, bad):
            rows += play(x, bad, past, new, seed)
    table = pd.DataFrame(rows).groupby("learned from", sort=False)
    result = table.mean().round(3)
    result["auc low"], result["auc high"] = table.auc.min().round(3), table.auc.max().round(3)
    with open("results/refused.json", "w") as file:
        json.dump(result.to_dict("index"), file, indent=1)
    print(result.to_string())


if __name__ == "__main__":
    main()
