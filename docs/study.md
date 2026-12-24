# Study guide

It takes an evening. Open the page first (`python -m http.server -d web`), press "Show a real customer" a few times and guess
whether they paid.

## 1. One customer by hand

A customer is one month late now and was always on time before. They use 60% of their limit of NT$120,000 and pay NT$2,000 a month.

| | Points |
|---|---:|
| Start | 583 |
| One month late now | −48 |
| Always on time before | 0 |
| Uses 60% | −7 |
| Pays NT$2,000 | −41 |
| Limit of NT$120,000 | −7 |
| **Score** | **480** |

510 points are needed, so 30 are missing. Without the late payment there would be 48 more. That is a reason, and also a way out.

## 2. What do points mean?

At 600 points there are 20 good customers for each bad one. Each 40 points more double that, and 40 less halve it:

| Score | Good for each bad | Risk |
|---:|---:|---:|
| 600 | 20 | 4.8% |
| 560 | 10 | 9.1% |
| 520 | 5 | 16.7% |
| 480 | 2.5 | 28.6% |

**Why doubling?** Logistic regression adds up *log-odds*. Points are log-odds with a friendlier scale, so adding points means
multiplying odds.

## 3. Where do the points come from?

Follow `Scorecard.fit` in `credit/scorecard.py`:

1. **Groups.** Each fact is cut into about ten groups. `cut` joins neighbours until the risk only goes one way and no group is tiny.
2. **Weight of evidence.** For each group: `log(share of all good customers / share of all bad customers)`. Zero means that the
   group says nothing. Below zero is bad news.
3. **Logistic regression** gives each fact a weight. Facts overlap (who is late now was often late before), so each one counts less
   than it would alone.
4. **Points.** Multiply, move the scale so that the best group has 0, and round.

**Do this:** change `DIRECTION` for `limit` to `+1` and run the tests and the report. What happens, and why is that good?

## 4. The numbers

- **AUC 0.766:** take one customer who paid and one who didn't. In 76.6% of all pairs, the card gives the better score to the right
  one. 50% would be guessing.
- **KS 0.414:** at the best line, the card stops a share of the bad customers that is 41.4 points larger than the share of good
  customers it stops. Banks love this number.
- **Calibration:** AUC only looks at the order. Calibration asks whether 12% really means 12 of 100. A price for risk needs both.

## 5. Questions people ask

**Why not the better model?**
It lets 115 fewer defaults through among about 21,000 customers. Against that stand reasons for each refusal, a card that an auditor
can read, and rules that can't be broken. For a decision about people I choose the card. For fraud alerts I might not.

**Can't you explain the black box with SHAP?**
SHAP describes what the model did for one customer, and it is useful for that. But it is an explanation next to the model. Here the
explanation *is* the model, so the two can't disagree.

**Why did you leave out sex and age?**
They add 0.002 AUC, and in many countries it is forbidden or restricted to use them for credit. Leaving them out doesn't make the
result fair, so I also measured it for each group.

**Is it fair?**
There are several definitions, and they contradict each other as soon as groups differ in their real risk. I show the approvals,
the refused good customers and the calibration for each group. Which of them has to be equal is a decision for people.

**Why no test on later data?**
The data has one month of answers. That is its largest weakness, and I would ask for this first.

**What is reject inference?**
A bank only learns how approved customers pay. If the next model learns from them alone, it knows nothing about the refused ones.
Banks try to estimate that, or approve a few risky customers on purpose to find out. I measured both sides in `credit/refused.py`:
learning from approved customers only, the card expects about half of the real risk of the refused.

**What would you do next?**
Test it on later months, watch whether new customers still look like the old ones, and ask the customers' service whether people
understand the reasons.
