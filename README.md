# Who should we invite back?

**A customer churn project for a retailer with a £525 offer budget.**

Imagine a shop can afford to contact 150 regular shoppers. Should it pick the people most likely to leave, the biggest spenders, or a mix of both?

I tested these choices using two years of orders from a UK gift retailer. A customer counts as having left if they go **90 days without buying again**. They may still return later.

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · [Download the original workbook (ZIP)](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip) · [Read the worked example](analysis.ipynb) · [See the numbers](reports/strategies.csv) · [Check the method](METHOD.md)

![Interactive offer planner showing September results](reports/preview.png)

**Try it yourself.** Download [index.html](https://github.com/arnavjena/customer-churn-prediction-retention/raw/refs/heads/main/index.html) using GitHub’s download button and open it in a browser. Change the offer success rate from 20% to 10%. Watch how quickly the case for spending £525 changes. No software setup is needed.

## What happened?

Of 1,102 eligible shoppers in September 2011, 223 went quiet. I used only earlier purchases to build each list, then checked who actually came back.

| How we pick 150 people | How many went quiet? | Estimated gain after costs |
|---|---:|---:|
| Combine risk and typical order value | 56 | £627 |
| Pick the highest risk | 68 | £441 |
| Pick the largest adjusted orders | 35 | £210 |
| Pick the longest gap since a purchase | 47 | £124 |

**The choice depends on the goal.** If the team wants to reach the most people who might leave, start with risk. If it wants to protect profit, test the combined list first. It found 12 fewer people who went quiet, yet their orders were valuable enough to put the estimate £185 ahead using unrounded figures.

The purchase history is real. **The offer is a simulation.** We have no evidence that these shoppers would change their minds because of a voucher.

## How the estimate works

Suppose the team pays £0.50 to reach each shopper and puts aside £3 for a voucher. It budgets the full £3 even if the shopper ignores it. Each extra order contributes 35% of its value after variable costs. Assume the offer brings back one in five people who would otherwise have stopped buying.

Consider a shopper with a 50% chance of leaving and a typical order of £200.

1. One extra sale would contribute £70.
2. A 50% risk of leaving and a 20% chance of changing their mind give a 10% chance of an extra sale.
3. The expected contribution is £7. Subtract £3.50 to contact them and the expected gain is **£3.50**.

We rank people by this gain and skip anyone at or below zero. In the September replay, 56 selected shoppers went quiet. Under our assumptions, that means about 11 extra orders, £1,152 in contribution and **£627 after costs**, or £1.19 net per £1 spent. At 10% offer success the gain falls to **£51**. Contacting all 1,102 under the original assumptions would lose about £424.

### When would the offer lose money?

Keep the same 150 contacts. If the offer works for just 9% of the 56 shoppers who would have left, the campaign loses about £7. At 10% it earns about £51. The [break-even calculation](METHOD.md#break-even-for-the-september-list) puts the tipping point at **9.1%**. The key question for a pilot is how many extra purchases the voucher actually causes.

## What could go wrong?

The model predicted that 32.5% of shoppers would go quiet. Only 20.2% did. That matters. Before checking September outcomes, the model predicted a £1,086 gain for the selected list. After checking, the same offer assumptions gave £627. Even the second figure is still an estimate.

The December tab is a planning example. The data ends on 9 December, so we cannot check the next 90 days. The [sample shortlist](reports/shortlist.csv) uses example codes that do not identify shoppers across months.

## What I would do next

- **Start small.** Test a £3 voucher valid for two weeks on a future group of repeat shoppers. Check marketing permission and remove anyone with an unresolved return or a recent offer.
- **Keep a fair comparison.** Randomly assign half the eligible shortlist to receive the offer and half to receive no extra contact. Track both groups for 90 days. Repeat across periods if the sample is too small for a clear answer.
- **Measure profit.** Compare average contribution per person after discounts, refunds and contact costs. Check complaints and unsubscribes too. Expand only if the improvement is credible and customer harm remains low.
- **Check the forecast each month.** Compare predicted and observed gaps once 90 days have passed. Review seasonal shifts and missing customer IDs before changing the model.

## Run the project

Use Python 3.12 in a fresh environment. From the project folder, run the commands below. The first training run downloads the original data and verifies the file. The tests can run on the included results without retraining. The dashboard only needs a browser.

```shell
python -m pip install -r requirements.txt
python train.py
python dashboard.py
python -m unittest -v
```

To score another compatible invoice export locally, see [the input instructions](METHOD.md#score-another-file). Only load trusted model files. Training rebuilds the model from source.

| Start here | What it does |
|---|---|
| [Notebook](analysis.ipynb) | Walks through the decisions and lets you change the numbers |
| [Customer histories](customers.py) | Cleans orders and separates past behavior from later outcomes |
| [Model comparison](train.py) | Learns from earlier periods and checks a later period |
| [Offer rules](policy.py) | Estimates the gain and applies the contact limit |
| [Dashboard builder](dashboard.py) | Fills the [page template](layout.txt) with example results |
| [Tests](test_project.py) | Checks date boundaries, offer costs and saved results |

Data credit · Daqing Chen, [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source has been cleaned, grouped by shopper and transformed into features, scores and example lists.
