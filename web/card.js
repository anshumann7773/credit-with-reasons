// The same arithmetic as credit/scorecard.py. tests/web.test.js compares both.

export const WORSE_IF_MORE = { late_now: true, late_before: true, used: true, paid: false, limit: false };

export function lost(card, customer) {
  return Object.fromEntries(Object.entries(card.points).map(([name, points]) =>
    [name, points[card.borders[name].filter((border) => customer[name] >= border).length]]));
}

export const score = (card, customer) => Object.values(lost(card, customer)).reduce((sum, p) => sum + p, card.start);

/** The probability that a customer with this score doesn't pay: 600 points mean 20 to 1, and 40 more double that. */
export const risk = (points) => 1 / (1 + 20 * 2 ** ((points - 600) / 40));

/** For each fact that a customer can influence: the nearest border that would be enough on its own. */
export function better(card, customer, cutoff) {
  const missing = cutoff - score(card, customer), now = lost(card, customer), found = {};
  if (missing <= 0) return found;
  for (const name of ["late_now", "used", "paid"]) {
    const enough = card.points[name].flatMap((p, n) => (p - now[name] >= missing ? [n] : []));
    if (enough.length) found[name] = WORSE_IF_MORE[name] ? card.borders[name][Math.max(...enough)] : card.borders[name][Math.min(...enough) - 1];
  }
  return found;
}
