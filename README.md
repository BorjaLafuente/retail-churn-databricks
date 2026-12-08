# Customer churn scoring and retention experiment design in Databricks

**A churn model that beats the current rule on the same campaign budget, shipped the Databricks way: registered in Unity Catalog, scored by a scheduled job into an audience table, and paired with a retention experiment designed and checked for power on historical data.**

An end-to-end project on the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) transactions (a UK online gift retailer, Dec 2009 – Dec 2011): a medallion pipeline (bronze → silver → gold) in PySpark and Spark SQL, a churn model tracked with MLflow, a scheduled scoring job, and the design of an A/B test for a win-back campaign.

## Highlights

- **Honest temporal validation.** Features are computed only from purchases before each monthly cutoff; the model is trained on cutoffs up to June 2011 and evaluated on September 2011, whose labels it never saw.
- **Compared with the rule it would replace.** "More than 90 days without buying" is the baseline. On the same audience size, the model contacts more customers who were about to leave and covers more of them. A gradient boosting model adds nothing over a logistic regression, so the simple model is kept.
- **Shipped as a scheduled job.** The model is registered in Unity Catalog with a `champion` alias. A four-task job rebuilds bronze, silver and gold and writes `gold_churn_scores`, the table a CRM tool would read.
- **Experiment designed before launch.** Baseline from history, minimum detectable effect and required sample size, deterministic hash assignment with balance and sample-ratio checks, and an A/A test to validate the analysis.
- **Findings about the data**, not just the model: the two sheets of the source file overlap, identical lines are real purchases, and the baseline repurchase rate is strongly seasonal.

## Architecture

```mermaid
flowchart LR
    A["online_retail_II.xlsx<br/>(2 sheets)"] --> B["bronze_transactions<br/>1,067,371 rows as received"]
    B --> C["silver_transactions<br/>1,044,848 typed lines<br/>overlap removed, lines classified"]
    C --> D["gold_customer_snapshots<br/>customer × monthly cutoff<br/>features + 90-day churn label"]
    D --> E["04_model<br/>MLflow runs, temporal validation"]
    E --> F["churn_model<br/>Unity Catalog, @champion"]
    D --> G["05_score<br/>(scheduled job)"]
    F --> G
    G --> H["gold_churn_scores<br/>audience table"]
    H --> I["06_experiment_design<br/>power, assignment, A/A test"]
    I --> J["gold_campaign_assignment"]
```

| Notebook | What it does |
|---|---|
| [`00_setup`](notebooks/00_setup.ipynb) | Creates the `workspace.retail` schema and the `raw` volume. |
| [`01_bronze`](notebooks/01_bronze.ipynb) | Reads both sheets of the Excel file as text, keeps the source sheet and the load time. |
| [`02_silver`](notebooks/02_silver.ipynb) | Resolves the overlap between sheets, types the columns, classifies each line (sale, cancellation, adjustment; product or service code) and flags quality issues. |
| [`03_gold`](notebooks/03_gold.ipynb) | One row per customer and monthly cutoff: recency, tenure, order counts in several windows, spend, cancellations, and the churn label. |
| [`04_model`](notebooks/04_model.ipynb) | Compares the rule, a logistic regression and gradient boosting on a later cutoff, tracks every run in MLflow and registers the chosen model. |
| [`05_score`](notebooks/05_score.ipynb) | Loads `churn_model@champion`, scores the latest snapshot and writes the audience table. |
| [`06_experiment_design`](notebooks/06_experiment_design.ipynb) | Designs a retention experiment on the high-risk audience. |

## Churn definition

The retailer has no contracts, so churn has to be defined: **a customer churns at a cutoff date if they make no purchase in the following 90 days.**

- Monthly cutoffs from December 2010 to September 2011, the last one with a full 90-day window before the data ends.
- A customer enters a cutoff if they bought in the previous 365 days.
- Features use only purchases before the cutoff, and the label only the 90 days after it.
- A last cutoff, 10 December 2011, has no label: it is the snapshot the job scores.

The churn rate varies from 67% (December 2010 cutoff) to 50% (September 2011), largely because many customers of a gift retailer buy once a year.

## Model results

Trained on the cutoffs from December 2010 to June 2011 (29,886 rows); evaluated on September 2011 (4,324 customers, churn rate 50.5%). The audience size is fixed by the rule: 2,405 customers had not bought for more than 90 days.

| Method | AUC | Average precision | Precision at the rule's audience | Recall at the rule's audience |
|---|---|---|---|---|
| Rule: more than 90 days without buying | 0.708 | 0.679 | 0.652 | 0.719 |
| **Logistic regression** | **0.766** | **0.743** | **0.680** | **0.750** |
| Gradient boosting | 0.755 | 0.711 | 0.680 | 0.749 |

- The model beats the rule on the same budget, by a modest margin: recency alone is already a strong signal.
- The final model is the logistic regression (log-transformed, standardised features), refitted on every labelled cutoff and registered as `workspace.retail.churn_model`.
- It **ranks** well but is **not calibrated** over time: it predicted a mean churn of 64% for September 2011, when the real rate was 50.5%. Risk tiers are therefore based on the ranking, not on probability thresholds.

### Where the model and the rule disagree

Latest scores (10 December 2011), by the rule's status and the model's risk tier (high = top 25%):

| Rule status | High risk | Medium | Low |
|---|---|---|---|
| Active (bought in the last 90 days) | 252 | 682 | 1,952 |
| Dormant (more than 90 days) | 814 | 383 | 179 |

252 recently active customers are high risk (mostly one-order customers the rule would only flag three months later), and 179 dormant customers are low risk (loyal customers with many orders, for whom a win-back discount would be wasted).

## Scheduled scoring

`retail_churn_scoring` is a Databricks job with four notebook tasks on serverless compute: `bronze → silver → gold → score`. Each task runs only if the previous one succeeded, so a failed quality check never overwrites the audience table. Training is kept out of the job on purpose: the job always loads the `champion` version, and promoting a new model is a matter of moving the alias. The job is scheduled weekly and paused, because the source is historical.

`gold_churn_scores` holds one row per customer with the churn probability, the risk tier, the rule's lifecycle status, a few context columns and the model version that produced the score.

## Retention experiment design

The question before launching a win-back campaign on the high-risk tier is not only whether it works, but **whether an experiment can tell**.

- **Design** (written before any analysis): randomisation by customer, repurchase within 90 days as the primary metric, analysed by assignment (opening or clicking an email is self-selected), guardrails on margin, order value and unsubscribes, a fixed 90-day horizon with a single readout, and a ship / iterate / kill rule.
- **Baseline from history.** Without any campaign, the high-risk tier repurchases at about **13%** in most months, but **23%** for the September cutoff, whose 90-day window includes the Christmas season. The baseline depends on when the campaign is launched.
- **Power.** With one week's high-risk audience (1,081 customers) and a 50/50 split, the minimum detectable effect is **5.7 percentage points** outside the autumn and **7.2** in autumn; an 80/20 split raises it to 7.2 and 9.0. Detecting a 5-point lift needs about 1,430 customers (2,225 in autumn), so the experiment should pool two to three weekly audiences.
- **Assignment.** A hash of the experiment id and the customer id gives each customer a stable bucket, so the split is random, reproducible and independent between experiments. Groups are balanced on risk, recency, orders and spend, and the sample-ratio test shows no mismatch. The result is written to `gold_campaign_assignment`.
- **A/A test.** Splitting a historical high-risk audience that nobody treated gives a difference of −3.7 points (95% CI −8.7 to +1.3, p = 0.15): no significant difference, as expected, and a concrete picture of the noise at this sample size. Repeated 2,000 times, 5.2% of A/A tests come out "significant" at α = 0.05, which is why the readout is fixed in advance and not checked daily.

## Data quality findings

- **The two sheets overlap.** Both sheets of the file contain 1–9 December 2010: 22,523 lines, identical in both, counts included (checked with `EXCEPT ALL` in both directions). Those days are kept from the second sheet only.
- **Identical lines are real purchases.** 11,812 lines are exact copies of another line in the same invoice. The same product also appears in several lines with different quantities, so the system records a new line each time an item is added to an order. The copies are kept (dropping them would undercount spend); they do not affect recency or frequency.
- **Not every stock code is a product.** Postage, fees, discounts, manual adjustments, samples, tests and gift vouchers are classified from an explicit list; some real products have non-standard codes, so a pattern alone would misclassify them. One product code had a trailing space.
- **An invoice can span two timestamps.** 83 invoices were recorded across a change of minute, so invoices are aggregated by number, not by number and time.
- **Missing customers.** 22.5% of lines have no customer ID. They are valid anonymous sales, kept in silver and excluded from customer analyses.

## Design decisions

- **Bronze reads everything as text**: invoice numbers and stock codes mix digits and letters; types are assigned in silver, where failed conversions are caught by blocking rules.
- **Silver and gold are rebuilt in full** rather than merged: the source is a closed historical file, and invoice lines have no unique key.
- **Simple model by choice**: the logistic regression matches gradient boosting, is easier to explain, and its coefficients show what drives the score (order history and recent activity).
- **Risk tiers from the ranking**: the model's probabilities drift with the season, its ordering does not.

## Limitations and next steps

- **Calibration.** Recalibrating the probabilities on the most recent cutoffs would make them usable for forecasting the number of customers lost, not only for ranking.
- **Uplift.** The model predicts who will leave, not who a campaign would change. Once an experiment has run, its data can train an uplift model to target customers whose decision the campaign actually changes.
- **Variance reduction.** Adjusting the experiment's analysis for pre-campaign behaviour (CUPED) would lower the minimum detectable effect without more customers.
- **Score history.** Appending each run's scores to a history table would allow monitoring the model on later outcomes.

## How to run it

Built on **Databricks Free Edition** (serverless compute, Unity Catalog).

1. Clone this repository into a Databricks Git folder.
2. Run `00_setup` and upload `online_retail_II.xlsx` to **Catalog → workspace → retail → Volumes → raw**.
3. Run the notebooks `01` to `06` in order. `04_model` registers the model and sets the `champion` alias that `05_score` and `06_experiment_design` load.
4. Optionally, create a job with `01_bronze`, `02_silver`, `03_gold` and `05_score` as dependent tasks.

The data is not included in the repository.

## Tech stack

Databricks (Free Edition) · PySpark · Spark SQL · Delta Lake · Unity Catalog · MLflow · scikit-learn · Databricks Jobs · Git folders

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository, licensed under CC BY 4.0.

## License

Code released under the [MIT License](LICENSE).

## Author

Borja Lafuente Rego — [LinkedIn](https://www.linkedin.com/in/borjalafuenterego/)
