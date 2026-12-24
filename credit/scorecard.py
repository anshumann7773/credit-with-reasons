"""A scorecard: a table of points that you can print, and a sum that you can do by hand.

1. Cut each fact into a few groups. Join neighbours until the risk only goes one way.
2. Give each group its weight of evidence: how much more common are good customers here than elsewhere?
3. A logistic regression decides how much each fact counts.
4. Turn the result into whole points.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# What must be true, whatever the data says: more of this is worse (+1) or better (-1).
DIRECTION = {"late_now": 1, "late_before": 1, "used": 1, "paid": -1, "limit": -1}

BASE, DOUBLE = 600, 40         # 600 points: 20 good customers for each bad one. 40 more points double that.
BASE_ODDS = 20


def cut(values: np.ndarray, bad: np.ndarray, direction: int, groups: int = 10, smallest: float = 0.03) -> list[float]:
    """The borders between the groups. A group goes from its lower border up to, but not including, the next one."""
    borders = np.unique(np.quantile(values, np.linspace(0, 1, groups + 1)[1:-1], method="higher"))
    if len(np.unique(values)) <= groups:
        borders = np.unique(values)[1:]
    # 410 instead of 413.67, because people have to read this
    borders = sorted({float(f"{b:.2g}") for b in borders if b > values.min()})
    while borders:
        group = np.searchsorted(borders, values, side="right")
        size = np.bincount(group, minlength=len(borders) + 1)
        rate = np.bincount(group, bad, minlength=len(borders) + 1) / np.maximum(size, 1)
        step = np.diff(rate) * direction
        small = np.flatnonzero(size < smallest * len(values))
        if len(small):
            n = small[0]                                # join it with the neighbour that is more alike
            if n == len(borders) or (n > 0 and abs(rate[n] - rate[n - 1]) < abs(rate[n] - rate[n + 1])):
                n -= 1
            borders.pop(n)
        elif (step <= 0).any():
            borders.pop(int(step.argmin()))
        else:
            break
    return borders


class WrongWay(ValueError):
    """A fact would give points for bad news. Somebody has to look at it, and probably leave it out."""

    def __init__(self, weights: dict[str, float]):
        self.fact = min(weights, key=weights.get)
        super().__init__(f"{self.fact} counts the wrong way: {weights}")


@dataclass
class Scorecard:
    borders: dict[str, list[float]] = field(default_factory=dict)
    points: dict[str, list[int]] = field(default_factory=dict)
    start: int = 0

    def fit(self, x: pd.DataFrame, bad: np.ndarray) -> "Scorecard":
        bad = np.asarray(bad, bool)
        evidence = {}
        for name in x:
            values = x[name].to_numpy()
            self.borders[name] = cut(values, bad, DIRECTION[name])
            group = np.searchsorted(self.borders[name], values, side="right")
            count = len(self.borders[name]) + 1
            good_share = (np.bincount(group, ~bad, count) + 0.5) / (~bad).sum()
            bad_share = (np.bincount(group, bad, count) + 0.5) / bad.sum()
            evidence[name] = np.log(good_share / bad_share)
        table = np.column_stack([evidence[name][self.groups(x)[name]] for name in x])
        line = LogisticRegression().fit(table, ~bad)
        # A fact that is bad news alone must not become good news next to the others.
        self.weights = dict(zip(x, line.coef_[0], strict=True))
        if min(self.weights.values()) < 0:
            raise WrongWay(self.weights)
        size = DOUBLE / np.log(2)
        exact = {name: size * self.weights[name] * evidence[name] for name in x}
        # Count from the best group of each fact, so that all points are deductions with a reason.
        self.points = {name: [round(p - max(values)) for p in values] for name, values in exact.items()}
        for name, points in self.points.items():
            same = [n for n in range(1, len(points)) if points[n] == points[n - 1]]
            self.points[name] = [p for n, p in enumerate(points) if n not in same]
            self.borders[name] = [b for n, b in enumerate(self.borders[name], 1) if n not in same]
        self.start = round(BASE + size * (line.intercept_[0] - np.log(BASE_ODDS)) + sum(map(max, exact.values())))
        return self

    def groups(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        return {name: np.searchsorted(self.borders[name], x[name].to_numpy(), side="right") for name in self.borders}

    def lost(self, x: pd.DataFrame) -> pd.DataFrame:
        """The points that each fact costs each customer. This is the whole explanation, nothing is left out."""
        return pd.DataFrame({name: np.array(self.points[name])[group] for name, group in self.groups(x).items()},
                            index=x.index)

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.start + self.lost(x).sum(axis=1).to_numpy()


def risk(score: np.ndarray) -> np.ndarray:
    """The probability that a customer with this score doesn't pay."""
    odds = BASE_ODDS * 2 ** ((np.asarray(score, float) - BASE) / DOUBLE)
    return 1 / (1 + odds)


def better(card: Scorecard, customer: pd.Series, cutoff: int, facts=("late_now", "used", "paid")) -> dict[str, float]:
    """For each fact that a customer can influence: the nearest border that would be enough on its own.

    This is true for the score. It is not a promise that somebody who does it will be a safer customer.
    """
    row = customer.to_frame().T.astype(float)
    missing = cutoff - card.score(row)[0]
    lost, found = card.lost(row).iloc[0], {}
    if missing <= 0:
        return found
    for name in facts:
        enough = [n for n, p in enumerate(card.points[name]) if p - lost[name] >= missing]
        if enough and DIRECTION[name] > 0:
            found[name] = card.borders[name][max(enough)]            # stay below this
        elif enough:
            found[name] = card.borders[name][min(enough) - 1]        # reach at least this
    return found
