# Predicting Next-Year Storefront Vacancy in Brooklyn

**By Zetong Li**

DS 201 Final Project

This project uses New York City's storefront registry to identify Brooklyn storefronts that may be vacant at the next year-end. It asks whether a neighborhood development team with a fixed review budget can find more future vacancies by using a model than by choosing locations at random. The notebook shows the workflow from cleaning annual filings to producing a ranked list for December 2026.

- [Open the notebook in Google Colab](https://colab.research.google.com/drive/1USIuINO14A5cuXYXHmsxuHnblET0lnob#scrollTo=5595a749))
- [View the Python notebook on GitHub](https://github.com/lize-max/Brooklyn_Storefront_Vacancy/blob/main/Brooklyn_Storefront_Vacancy.ipynb)
- [View the Brooklyn storefront CSV](https://github.com/lize-max/Brooklyn_Storefront_Vacancy/blob/main/Brooklyn_Storefronts.csv)
[**View the Project Website (GitHub Pages)**](https://lize-max.github.io/Brooklyn_Storefront_Vacancy/)

## Contents

- [Introduction](#introduction)
- [Data organization](#data-organization)
  - [Data source and scope](#data-source-and-scope)
  - [Key fields and data preparation](#key-fields-and-data-preparation)
- [Exploratory data analysis](#exploratory-data-analysis)
  - [Matching coverage across years](#matching-coverage-across-years)
  - [How common was next-year vacancy?](#how-common-was-next-year-vacancy)
  - [Earlier vacancy and future vacancy](#earlier-vacancy-and-future-vacancy)
- [Modeling and evaluation](#modeling-and-evaluation)
  - [Training, validation, and test sets](#training-validation-and-test-sets)
  - [Model comparison](#model-comparison)
  - [Held-out results](#held-out-results)
  - [Confusion matrix and error analysis](#confusion-matrix-and-error-analysis)
  - [What happens with a smaller shortlist?](#what-happens-with-a-smaller-shortlist)
- [Conclusions](#conclusions)
- [More information](#more-information)
- [Data sources](#data-sources)

## Introduction

When a storefront becomes vacant, a commercial corridor loses a place where people can shop, work, or use a service. A local business improvement district may want to check in with businesses at risk or monitor changes along its commercial streets. Staff time limits how many locations it can review. This project considers a team with enough time to review one in five eligible storefronts.

**Research question.** Among Brooklyn storefronts reported occupied or leased at the end of a year, can a model identify more of the locations that will be reported vacant the following December 31 than a random sample of the same size?

I define the outcome at the storefront location. A location enters the analysis when it is occupied at the baseline year-end, and the model uses information from that snapshot and earlier years. I compare the number of future vacancies found under two strategies with the same budget. One strategy starts with the highest model scores, and the other chooses storefronts at random.

## Data organization

### Data source and scope

The New York City Department of Finance collects annual storefront filings from property owners. The public data include ground-floor and second-floor commercial spaces registered with the city. Each year-end status refers to the reported condition of the storefront on December 31. Some filings also record a supplemental status for the following year. [NYC Open Data](https://data.cityofnewyork.us/d/92iy-9c3n)

The source snapshot contains **481,097 filings** across the five boroughs. Restricting it to Brooklyn leaves **114,089 filings**, including multiple years for some locations. The repository CSV preserves the fields used in the notebook and includes separate latitude and longitude columns. I use the records with known year-end status through 2025 to form historical outcomes. In this snapshot, the 329 records labeled 2026 have no December 31 vacancy status.

### Key fields and data preparation

| Source field | Meaning | Role in the analysis |
| --- | --- | --- |
| `borough` | Borough named in the filing | Filters the source to Brooklyn. |
| `reporting_year` | Reporting period for the filing | Places each year-end observation in the correct year. |
| `borough_block_lot` | Borough, block, and lot identifier | Identifies the tax lot for matching and parcel-level features. |
| `property_street_address_or` | Reported property or storefront address | Distinguishes addresses within lots. |
| `unit` | Reported unit, when available | Helps distinguish storefronts at the same address. |
| `zip_code` | Storefront ZIP code | Describes location and supports a ZIP-level vacancy feature. |
| `construction_reported` | Construction status reported at year-end | Provides a baseline condition for the model. |
| `vacant_on_12_31` | Reported December 31 occupancy status | Defines baseline eligibility and the next-year outcome. |

1. **Standardize the reporting year and status.** An entry such as `2022 and 2023` represents December 2022 for the year-end vacancy field. I standardize `Y/YES` and `N/NO` and treat blanks as unknown.
2. **Match the same location over time.** I combine the tax lot, cleaned address, and unit. I exclude records with ambiguous keys so one baseline record links to at most one follow-up.
3. **Build the outcome.** I start with the occupied storefronts in year *t* and look for each location in the December filing for year *t + 1*. I assign **1** when it was reported vacant and **0** when it was reported occupied or leased at follow-up. Training and testing use rows with a known outcome.
4. **Build the predictors.** The model uses ZIP code, construction at baseline, the storefront's own status one year before baseline, the baseline ZIP-level vacancy share, the number of storefronts on its tax lot, and the number of other vacant storefronts on that lot. ZIP-level rates use baseline reports for ZIP codes with at least 30 observations.

## Exploratory data analysis

### Matching coverage across years

The share of eligible storefronts with a known next-year status ranged from **36.0%** to **79.7%**. This is important because the model learns from and is evaluated on the part of the registry that could be linked across adjacent years.

| Baseline → outcome year | Eligible occupied storefronts | Known follow-up | Follow-up coverage |
| --- | ---: | ---: | ---: |
| 2021 → 2022 | 7,945 | 5,543 | 69.8% |
| 2022 → 2023 | 7,814 | 2,816 | 36.0% |
| 2023 → 2024 | 5,301 | 2,613 | 49.3% |
| 2024 → 2025 | 7,538 | 6,008 | 79.7% |

![Cross-year matching coverage from 36.0% to 79.7% across four cohorts](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%222021-2022%22%2C%222022-2023%22%2C%222023-2024%22%2C%222024-2025%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B69.8%2C36%2C49.3%2C79.7%5D%2C%22backgroundColor%22%3A%5B%22%23087e83%22%2C%22%23087e83%22%2C%22%23087e83%22%2C%22%23087e83%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20matching%20coverage%20by%20cohort%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A100%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Eligible%20storefronts%20matched%20%28%25%29%22%7D%7D%7D%7D%7D)

### How common was next-year vacancy?

Vacancy was uncommon in both training transitions. It occurred in **121 of 5,543** matched storefronts from 2021 to 2022 and in **82 of 2,816** from 2022 to 2023. The two groups together contain **203 vacancies out of 8,359 observations**. A model that always predicted continued occupancy would have high accuracy while finding none of the next-year vacancies. That is why I focus on how many real vacancies the review list catches and how many reviews it takes.

![Vacancy rates of 2.18% and 2.91% for the two training transitions](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%222021%20to%202022%22%2C%222022%20to%202023%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B2.18%2C2.91%5D%2C%22backgroundColor%22%3A%5B%22%23243b53%22%2C%22%23087e83%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A92%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20vacancy%20was%20uncommon%20in%20training%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A4%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Vacant%20at%20the%20next%20year-end%20%28%25%29%22%7D%7D%7D%7D%7D)

### Earlier vacancy and future vacancy

I compared storefronts that were all occupied at baseline according to what was known one year earlier. If the location had previously been reported vacant, **6.7%** became vacant again at the next year-end. The rate was **2.2%** among locations with earlier reported occupancy and **2.7%** among those with no matched earlier status. The prior-vacancy group contained only **223** training observations, so its higher rate is a useful lead with a relatively small sample.

![Next-year vacancy rates of 2.2%, 2.7%, and 6.7% by earlier reported status](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%22Occupied%22%2C%22Unobserved%22%2C%22Vacant%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B2.2%2C2.7%2C6.7%5D%2C%22backgroundColor%22%3A%5B%22%23243b53%22%2C%22%2365758b%22%2C%22%23087e83%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20vacancy%20by%20earlier%20status%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A8%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20vacancy%20%28%25%29%22%7D%7D%7D%7D%7D)

## Modeling and evaluation

### Training, validation, and test sets

| Stage | Baseline → outcome year | Labeled observations | Purpose |
| --- | --- | ---: | --- |
| Training | 2021 → 2022 and 2022 → 2023 | 8,359 | Fit the candidate models. |
| Validation | 2023 → 2024 | 2,613 | Choose a model using recall at the 20% review budget. |
| Final test | 2024 → 2025 | 6,008 | Estimate performance on a later year. |

The time split reflects how the model would be used once the baseline filings are available. Predictors describe conditions through the baseline year-end. The following December status enters only as the label. The pipeline fits median imputation and scaling for numeric variables and one-hot encoding for categorical variables using the training data for each fit.

### Model comparison

I compared regularized logistic regression with a random forest. Logistic regression provides a simple baseline for ranking storefronts, and the random forest can capture interactions between conditions. Both models use class weights to account for the low frequency of vacancy.

| Model | Vacancies found in 522 validation reviews | Recall at 20% | Average precision |
| --- | ---: | ---: | ---: |
| Logistic regression (`C = 0.1`) | **14** | **26.9%** | 0.0259 |
| Random forest (depth 5) | 13 | 25.0% | **0.0297** |
| Logistic regression (`C = 1.0`) | 13 | 25.0% | 0.0230 |
| Random forest (depth 10) | 12 | 23.1% | 0.0271 |

I selected logistic regression with `C = 0.1` because it found the most vacancies at the specified review budget. The top candidates were separated by one vacancy on validation, so I used the later test cohort to see how the selected model performed. I refit the selected configuration on training and validation before scoring the test year.

### Held-out results

Out of **6,008** matched test storefronts, **96** were reported vacant at the next year-end. Reviewing the **1,201** locations at the top of the ranking found **28** of those vacancies. A random sample of the same size would find **19.2** on average. The model therefore found about **1.46 times** as many vacancies as the expected random list in this cohort.

![Bar chart showing 28 vacancies found by the model and 19.2 expected under random selection](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%22Model%20ranking%22%2C%22Random%20selection%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B28%2C19.2%5D%2C%22backgroundColor%22%3A%5B%22%23087e83%22%2C%22%2365758b%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Vacancies%20found%20with%20a%2020%25%20review%20budget%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A35%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Vacancies%20found%22%7D%7D%7D%7D%7D)

| Metric | Model ranking | Random selection |
| --- | ---: | ---: |
| Locations reviewed | 1,201 | 1,201 |
| Vacancies found | **28** | 19.2 expected |
| Recall | **29.2%** | 20.0% expected |
| Precision | **2.3%** | 1.6% expected |

**Recall** measures the share of all observed vacancies that the list captured. **Precision** measures the share of reviews that found a vacancy. The model's average precision across thresholds was **0.023**, compared with a no-skill reference of **0.016**, and its ROC AUC was **0.547**. Together, these metrics point to a modest improvement in ranking in a test set where vacancy was rare.

### Confusion matrix and error analysis

| Actual year-end outcome | Outside the shortlist | Inside the shortlist |
| --- | ---: | ---: |
| Occupied or leased | 4,739 | 1,173 |
| Vacant | 68 | 28 |

The team would review **1,173 locations** that stayed occupied and miss **68** of the **96** vacancies. At this scale, a score is a starting point for deciding which locations to check. Staff still need to verify a location's condition.

The earlier-status breakdown also shows where the model concentrated reviews. It sent **1,051 of 1,201** reviews to locations whose earlier status could not be matched and found **23 of the 65** vacancies in that group. Among locations with previously reported occupancy, it found **3 of 29** vacancies. Both vacancies in the previously vacant group were found, and that group had only two positive examples in the test set.

### What happens with a smaller shortlist?

| Share reviewed | Locations reviewed | Vacancies found | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Top 5% | 300 | 6 | 2.0% | 6.3% |
| Top 10% | 600 | 15 | 2.5% | 15.6% |
| Top 20% | 1,201 | 28 | 2.3% | 29.2% |

These rows use the same scores and the same held-out cohort. Cutting the list from 20% to 10% saves **601 reviews** and finds **13 fewer vacancies**, with precision moving from **2.3% to 2.5%**. The 5% list has lower precision than either larger list in this test. A shorter list therefore cuts workload, while any improvement in precision depends on how well the highest scores concentrate actual vacancies.

## Conclusions

### Main findings

1. **The 20% ranking beat the random baseline in the held-out year.** The model found 28 observed vacancies, compared with about 19 expected with the same number of random reviews.
2. **Prior vacancy was a useful descriptive signal.** In the training data, a previously vacant storefront was more often reported vacant the next year than one with reported earlier occupancy.
3. **The gains are modest for a team in the field.** A staff member following the 20% list would find a vacancy in about two or three of every 100 reviews. The project results support trying the ranking on a small scale and tracking the results alongside a random comparison group.

### Deployment and future directions

I refit the selected model with all labeled transitions through the December 2025 outcome. The notebook ranks **7,730** storefronts that were reported occupied at the 2025 year-end and flags **1,546** at the 20% budget. The list describes estimated risk for December 2026. Its performance can be evaluated once the next set of December filings is available.

A follow-up analysis could test the ranking on another year and measure whether missing reports are more common in certain locations. A future model could also add dated information such as commercial building permits. Additional data would need a clear date so the model can use only what was available when each prediction would have been made.

### Limitations

The analysis covers storefronts with comparable filings, and matching coverage changes across years. The reported December status captures a single date, so a storefront could become vacant and reopen between annual observations. The model performs a ranking task within the studied Brooklyn cohorts. Its scores are used for relative review priority.

## More information

### Run the notebook in Google Colab

1. [Open the project notebook in Colab](https://colab.research.google.com/github/lize-max/Brooklyn_Storefront_Vacancy/blob/main/Brooklyn_Storefront_Vacancy.ipynb).
2. Select **Runtime → Run all**. The notebook downloads the Brooklyn subset of the public dataset automatically.
3. Check the `brooklyn_outputs/` folder in the Colab Files pane for charts, the trained model, and `brooklyn_storefront_risk_2026.csv`.

To reproduce the results using the repository snapshot, download the Brooklyn CSV, upload it to the Colab runtime, and set `LOCAL_SNAPSHOT = Path("Brooklyn_Storefronts.csv")` in the first code cell. The supplied CSV contains the same model inputs as the project snapshot.

### Tutorial and presentation videos

- **Tutorial walkthrough** · YouTube link pending
- **Presentation of findings** · YouTube link pending

### Project website

- [GitHub Pages project website](https://lize-max.github.io/Brooklyn_Storefront_Vacancy/)
- [GitHub repository](https://github.com/lize-max/Brooklyn_Storefront_Vacancy)

## Data sources

- New York City Department of Finance. [Storefronts Reported Vacant or Not](https://data.cityofnewyork.us/d/92iy-9c3n).
- U.S. General Services Administration. [Data.gov catalog entry](https://catalog.data.gov/dataset/storefronts-reported-vacant-or-not).
