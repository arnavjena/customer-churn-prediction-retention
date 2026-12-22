# How the customer lists were built

## Start with purchase history

The [UCI workbook](https://archive.ics.uci.edu/dataset/502/online+retail+ii) spans 1 December 2009 to 9 December 2011. Both sheets together contain 1,067,371 lines. An invoice with ten products can occupy ten rows.

- 243,007 lines lacked a shopper ID before cleaning. They cannot be linked reliably. Buyers who always shop anonymously are outside this study.
- 34,335 rows repeated exactly across the combined sheets. This count can overlap with missing IDs. Keeping one copy could remove genuine identical items. After both steps, 797,885 lines remained.
- A product code beginning with five digits is our rule of thumb for merchandise. It removes many fees but can also miss unusual product codes. We kept 776,577 positive sales lines and 17,586 negative return lines. We excluded 3,722 other lines. See [cleanup counts](reports/cleanup.json).
- Each customer needed two distinct purchase invoices in the last 180 days, including one in the last 60. Each outcome covers the following 90 days. A purchase on the cutoff day counts toward the outcome. A return alone does not. The business could choose a different gap for less frequent buyers.

## Keep the calendar in order

| Cutoff | Role | Eligible | Went quiet |
|---|---|---:|---:|
| 1 June 2010 | Train | 1,085 | 313 |
| 1 September 2010 | Train | 1,103 | 233 |
| 1 December 2010 | Train | 1,629 | 726 |
| 1 March 2011 | Adjust probability estimates | 977 | 283 |
| 1 June 2011 | Choose model | 1,049 | 281 |
| 1 September 2011 | Final check | 1,102 | 223 |
| 1 December 2011 | Illustrative planning | 1,639 | Unknown |

Each outcome window ends before the next cutoff. The same shopper can appear in different periods, as in recurring marketing. The 3,817 training examples represent 2,237 shoppers. Shopper IDs are excluded from the model. Generalization to entirely new customers remains untested.

## Learn what signals matter

Inputs include order count, typical and total spend, days since purchase, time between first and last order in the window, number of products, recent order count and the share of sales returned. Two additional features measure changes in buying habits.

- **Gap ratio** divides days since the last order by the usual interval between orders, with a seven-day minimum. A three-week gap is more unusual for a weekly buyer than a monthly one.
- **Change in orders** subtracts the average order count per 60 days in the earlier 120 days from the last 60 days.

The [shuffle check](reports/importance.csv) replaces each input with randomly reordered values five times. Order count caused the biggest fall in ranking quality, followed by the span of purchase dates and total spending. These patterns do not explain why anyone left. Several inputs overlap, so their contributions cannot be added.

## Choose the model before looking at September

Fewer shoppers leave than stay. We compared ordinary logistic regression with a version giving extra weight to the rarer group, a random forest with balanced weights, and gradient boosted trees. We left the later customer groups at their observed proportions. We used March to fit a logistic correction to each model’s scores, a process called calibration.

[June results](reports/validation.csv) favored boosted trees on Brier score, the average squared difference between a predicted probability and the actual zero or one outcome. Lower is better. The four scores ranged from 0.1727 to 0.1747. This is a small difference. Logistic regression gave the highest simulated June gain. We prioritized probability quality because the planner supports different budgets and offer costs.

| September measure | Result | Plain meaning |
|---|---:|---|
| Average precision | 0.428 | Ranking quality across cutoffs. A random ranking starts near the 0.202 event rate. |
| ROC AUC | 0.759 | In roughly 76% of pairs, a shopper who went quiet ranked above one who returned. |
| Brier score | 0.1555 | Probability error. The model still overestimated risk across all five groups. |
| Precision at 150, combined list | 37.3% | 56 of 150 selected shoppers went quiet. |
| Recall at 150, combined list | 25.1% | We reached 56 of all 223 shoppers who went quiet. |

Use [risk groups](reports/risk_groups.csv) to check probabilities and [contact limits](reports/capacity.csv) to see the trade-off. At 50 contacts precision was 52% and recall 11.7%. At 250 they were 35.2% and 39.5%. Changing limits after seeing September is exploratory. A new period is needed to test a revised policy.

## Separate evidence from assumptions

Estimate the value of one extra order using the median historical invoice, capped at £300 to limit the influence of wholesale orders. Multiply by one minus the ratio of returns to spending, bounded between zero and one. Returns may relate to earlier purchases outside the history window.

For each shopper, predicted net gain equals risk × offer success × adjusted order value × margin − fixed cost. After selection, September’s replay replaces risk with the observed zero or one outcome. The [scenario table](reports/sensitivity.csv) recomputes eligibility at each success rate. With the original 150 held fixed, the offer must bring back about 9.1% of the 56 shoppers who left to cover the budget.

This assumes equal response among potential leavers, one additional order, no change to other shoppers’ purchases and full offer cost for all contacts. A ranking model cannot learn the causal effect of a voucher from these invoices. A randomized trial would also need to check whether purchases were simply brought forward.

## Break-even for the September list

In [September](reports/september.csv), the adjusted order values of the 56 selected shoppers who went quiet total £16,454.37. At a 35% margin, one extra order from each would contribute £5,759.03. Divide the £525 budget by that contribution to get the break-even response rate of about 9.1%. This holds the original 150 contacts fixed and assumes the same response rate for each shopper who went quiet. The [sensitivity table](reports/sensitivity.csv) instead recalculates who qualifies when the rate changes.

## Score another file

Use an export with the original headers `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID` and `Country`. Use numeric shopper IDs, dates in YYYY-MM-DD HH:MM:SS format and prices in pounds. Supply a complete 180 days of prior history. The date argument is the first prediction day.

```shell
python score.py private/invoices.csv 2011-12-01 --limit 150
```

Keep local inputs in a folder called `private`. Git ignores that folder and root-level CSV files including `private_shortlist.csv`, which contains the original shopper IDs. These files are still readable on your computer. The script checks that sales history reaches back 180 days and includes a sale in the final week before the forecast date. Those checks cannot detect gaps in the middle of an export. The dashboard uses only the supplied historical examples. It does not accept customer uploads. Applying this old UK model to another business requires new training and validation.
