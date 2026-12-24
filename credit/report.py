"""Compare the scorecard with models that nobody can explain, and see who gets refused.

    python -m credit.report      # writes results/report.json and web/card.json

Every customer is scored by models that were trained without them (5 folds).
"""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit.data import PRIVATE, features, load
from credit.scorecard import Scorecard, risk

APPROVED = 0.7                 # compare the models if each approves the best 70%


def boosted() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(learning_rate=0.04, max_iter=180, max_leaf_nodes=12, min_samples_leaf=40,
                                          l2_regularization=5, random_state=0)


def ks(bad: np.ndarray, risk: np.ndarray) -> float:
    """The largest distance between the shares of bad and good customers that are above the same risk."""
    order = np.argsort(risk, kind="stable")
    distance = np.cumsum(bad[order]) / bad.sum() - np.cumsum(~bad[order]) / (~bad).sum()
    last = np.append(np.diff(risk[order]) != 0, True)
    return float(np.abs(distance[last]).max())


def out_of_fold(customers: pd.DataFrame) -> pd.DataFrame:
    bad = customers.DEFAULT.to_numpy()
    five, everything = features(customers), customers.drop(columns="DEFAULT")
    tables = {"boosted trees, same five facts": five,
              "boosted trees, all 19 columns": everything.drop(columns=PRIVATE),
              "boosted trees, also sex, age, education, marriage": everything}
    risks = {name: np.empty(len(bad)) for name in ["scorecard", *tables]}
    for past, new in StratifiedKFold(5, shuffle=True, random_state=0).split(five, bad):
        risks["scorecard"][new] = risk(Scorecard().fit(five.iloc[past], bad[past]).score(five.iloc[new]))
        for name, table in tables.items():
            model = boosted().fit(table.iloc[past], bad[past])
            risks[name][new] = model.predict_proba(table.iloc[new])[:, 1]
    return pd.DataFrame(risks)


def approve(risk: np.ndarray, share: float = APPROVED) -> np.ndarray:
    """Approve the safest customers. Many have the same score, so chance decides at the border."""
    chance = np.random.default_rng(0).random(len(risk))
    order = np.lexsort((chance, risk))
    approved = np.zeros(len(risk), bool)
    approved[order[:round(share * len(risk))]] = True
    return approved


def compare(risks: pd.DataFrame, bad: np.ndarray, resamples: int = 200) -> dict:
    choose = np.random.default_rng(0)
    samples = [choose.integers(len(bad), size=len(bad)) for _ in range(resamples)]
    first = np.array([roc_auc_score(bad[s], risks.scorecard.to_numpy()[s]) for s in samples])
    result = {}
    for name in risks:
        r = risks[name].to_numpy()
        chance = np.array([roc_auc_score(bad[s], r[s]) for s in samples]) if name != "scorecard" else first
        approved = approve(r)
        result[name] = {
            "auc": round(roc_auc_score(bad, r), 4), "auc range": np.percentile(chance, [5, 95]).round(4).tolist(),
            "better than the scorecard by": np.percentile(chance - first, [5, 95]).round(4).tolist(),
            "ks": round(ks(bad, r), 3), "brier": round(float(((r - bad) ** 2).mean()), 4),
            "defaults among approved": round(float(bad[approved].mean()), 4),
            "defaults approved": int(bad[approved].sum())}
    return result


def calibration(r: np.ndarray, bad: np.ndarray) -> list[dict]:
    group = np.argsort(np.argsort(r, kind="stable"), kind="stable") * 10 // len(r)
    return [{"expected": round(float(r[group == g].mean()), 3), "happened": round(float(bad[group == g].mean()), 3)}
            for g in range(10)]


def fairness(customers: pd.DataFrame, r: np.ndarray, bad: np.ndarray) -> list[dict]:
    approved = approve(r)
    groups = {"men": customers.SEX == 1, "women": customers.SEX == 2,
              "under 30": customers.AGE < 30, "30 to 49": customers.AGE.between(30, 49),
              "50 and older": customers.AGE >= 50}
    return [{"group": name, "customers": int(g.sum()), "defaults": round(float(bad[g].mean()), 3),
             "expected": round(float(r[g].mean()), 3), "approved": round(float(approved[g].mean()), 3),
             "good customers refused": round(float((~approved[g & ~bad]).mean()), 3)}
            for name, g in ((name, g.to_numpy()) for name, g in groups.items())]


def page(customers: pd.DataFrame, card: Scorecard) -> dict:
    """What the web page needs: the card, how many customers have each score, and some real ones to look at."""
    five, bad = features(customers), customers.DEFAULT.to_numpy()
    score = card.score(five)
    some = np.random.default_rng(0).choice(len(five), 400, replace=False)
    return {"start": card.start, "borders": card.borders, "points": card.points,
            "cutoff": int(np.quantile(score, 1 - APPROVED)),
            "scores": [{"score": int(s), "good": int((~bad[score == s]).sum()), "bad": int(bad[score == s].sum())}
                       for s in np.unique(score)],
            "customers": [{**{k: round(float(v), 6) for k, v in five.iloc[n].items()}, "score": int(score[n]),
                           "bad": bool(bad[n])} for n in some]}


def main() -> None:
    customers = load()
    bad, risks = customers.DEFAULT.to_numpy(), out_of_fold(customers)
    scorecard = risks.scorecard.to_numpy()
    card = Scorecard().fit(features(customers), bad)
    result = {"customers": len(bad), "defaults": int(bad.sum()), "models": compare(risks, bad),
              "calibration": calibration(scorecard, bad), "fairness": fairness(customers, scorecard, bad),
              "card": {"start": card.start, "borders": card.borders, "points": card.points}}
    with open("results/report.json", "w") as file:
        json.dump(result, file, indent=1)
    with open("web/card.json", "w") as file:
        json.dump(page(customers, card), file)
    print(pd.DataFrame(result["models"]).T.to_string(), "\n")
    print(pd.DataFrame(result["calibration"]).T.to_string(), "\n")
    print(pd.DataFrame(result["fairness"]).to_string(index=False), "\n")
    print("start", card.start)
    for name in card.points:
        print(f"{name:12}", card.borders[name], card.points[name])


if __name__ == "__main__":
    main()
