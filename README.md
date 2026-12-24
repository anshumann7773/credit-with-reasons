# Credit with reasons

**A credit score that you can add up by hand, and an honest measurement of what that costs.** Everybody starts with 583
points, and each fact takes some away. If somebody is refused, the points say why, and which change would have been enough.

| Fact | Points |
|---|---|
| A payment is late now | one month −48, two or more −109 |
| Late in the five months before | one −26, two −43, three or four −53, five −72 |
| Paid each month, on average | from 0 (NT$12,000 or more) down to −56 (less than NT$410) |
| Credit limit | from 0 (NT$360,000 or more) down to −13 (less than NT$30,000) |
| Used of the limit | from 0 (less than 32%) down to −9 (98% or more) |

That is the whole model. It was learned from 29,965 credit card customers in Taiwan, of whom 22% didn't pay their next bill.

**[Try it in your browser](https://anshumann7773.github.io/credit-with-reasons/)**

[![A customer with 480 points: every deduction, the refusal, and two ways to approval](docs/page.jpg)](https://anshumann7773.github.io/credit-with-reasons/)

## What does an explanation cost?

I compared the card with boosted trees, which nobody can explain in a letter to a customer. Every customer was scored by models
that had not seen them.

| | AUC | KS | Defaults if 70% are approved |
|---|---:|---:|---:|
| **This card** | 0.766 | 0.414 | 2,524 (12.0%) |
| Boosted trees, same five facts | 0.782 | 0.426 | 2,461 (11.7%) |
| Boosted trees, all 19 columns about credit | 0.782 | 0.432 | 2,412 (11.5%) |
| The same, plus sex, age, education and marriage | 0.784 | 0.434 | 2,409 (11.5%) |

The black box is better, and the difference is not luck (0.015 to 0.020 AUC in 90% of resamples). In practice it means 115 more
defaults among 20,976 approved customers. In return, every decision has complete reasons. In the United States a lender has to
give the main reasons for a refusal, and European rules go in the same direction.

Two more things that the table shows:

- **Five facts are enough.** All the other columns about credit add nothing to the AUC.
- **Sex, age, education and marriage are not worth it.** Using them improves the AUC by 0.002, and prevents 3 defaults.

## Can you trust the number?

If the card says 12%, about 12 of 100 should fail to pay. All customers in ten equal groups, from the safest to the riskiest:

| Expected | 7.0% | 9.3% | 10.5% | 12.1% | 14.0% | 15.5% | 17.4% | 24.2% | 40.5% | 70.5% |
|---|---|---|---|---|---|---|---|---|---|---|
| **Happened** | 7.1% | 8.6% | 8.5% | 10.5% | 14.1% | 17.4% | 18.1% | 25.8% | 42.1% | 69.0% |

## Is it fair?

The card has never seen sex or age. The results still differ:

| | Didn't pay | Card expected | Approved | Good customers refused |
|---|---:|---:|---:|---:|
| Men | 24.2% | 23.2% | 67.7% | 22.4% |
| Women | 20.8% | 21.4% | 71.5% | 20.0% |
| Under 30 | 22.9% | 23.9% | 66.3% | 24.3% |
| 30 to 49 | 21.2% | 20.9% | 72.5% | 18.9% |
| 50 and older | 25.3% | 23.8% | 67.3% | 22.3% |

Good customers under 30 are refused most often, and the card also expects slightly too much risk from them. "We don't use age" is
not an answer to that. These numbers don't decide what is fair, but they have to be on the table.

## The trap: learning only from approved customers

A bank never sees how refused people would have paid. This data has everybody's answer, so I can play it through: a first card
approves the best 60%, and the next card learns from what the bank can see (`credit/refused.py`, 20 rounds).

| The next card learns from | AUC | Risk it expects of the refused | What really happens |
|---|---:|---:|---:|
| Everybody (no bank can do this) | 0.767 | 38.7% | 39.3% |
| Approved customers only | 0.684 | 20.8% | 39.3% |
| Approved customers, and 1 of 10 refused | 0.766 | 38.8% | 39.3% |

A bank that trusts its own data believes that the people it refused are half as risky as they are. The more it relies on that, the
worse the next card gets. The cure is old and unpopular: give a card to a few of the refused, on purpose, and count each of
them for ten. Those cards will lose money, and that is the price of knowing.

## Rules that the data can't break

- **Later is never better.** For each fact, I decide which direction is bad. Groups are joined until the risk goes that way.
- **No strange weights.** If a fact counts the wrong way next to the others, `fit` refuses to make a card. This happened: "share
  of the bill that was paid back" would have *taken* points from people who paid back more. I removed it.
- **Nothing is hidden.** The score is exactly the start minus the points, and a test checks it for thousands of customers.

## Run it

```bash
pip install -r requirements.txt
python -m credit.report              # downloads 5.5 MB once, then takes about 10 seconds
python -m credit.refused             # learning only from approved customers
python -m http.server -d web         # change the facts and watch the points
```

```bash
pip install -r requirements-dev.txt && pytest && node --test tests/web.test.js
```

| File | What it does |
|---|---|
| `credit/scorecard.py` | groups, points, reasons and ways out. Start here |
| `credit/data.py` | the customers and the five facts |
| `credit/report.py` | the comparison, calibration and fairness |
| `credit/refused.py` | what a bank learns if it only sees approved customers |

To learn the subject with this project, read [docs/study.md](docs/study.md).

## What it doesn't prove

- **One month in one country.** All answers are from October 2005, in the middle of a credit card crisis in Taiwan. I can't test
  whether the card still works a year later. A bank would have to.
- **These people already had a card.** The score judges customers, not applicants. Nobody knows how those who never got a card
  would have paid.
- **A way out is about the score, not about life.** The card says "NT$12,000 a month would have been enough". It doesn't show that
  paying more makes somebody a safer customer.
- **I looked at the results while building it.** The choice of facts was made on the same customers, so the numbers may be a
  little too good. The black box has settings chosen by hand, and a tuned one may be a little better.

## Data

I-Cheng Yeh, *Default of Credit Card Clients*, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350),
CC BY 4.0. I removed 35 rows that appear twice. The codes −2, −1 and 0 for payments are not all documented. Here they all count as
"not late".

The code has the MIT licence. The fonts in `web/fonts` have the SIL Open Font License.

I built this project with the help of an AI coding assistant.
