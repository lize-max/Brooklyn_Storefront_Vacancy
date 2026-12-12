# Predicting Next-Year Storefront Vacancy in Brooklyn

**Zetong Li** · DS 201 Final Project

## Project links

- [Python notebook](./Brooklyn_Storefront_Vacancy.ipynb)
- [Google Colab](https://colab.research.google.com/) — Upload the notebook using **File → Upload notebook**, then choose **Runtime → Run all**.
- Tutorial walkthrough (YouTube) — *Link pending*
- Findings presentation (YouTube) — *Link pending*
- Project website (GitHub Pages) — *Link pending*

## Introduction

Vacant storefronts can leave gaps along commercial streets. A neighborhood development team with time to visit only one in five storefronts needs to decide where to start. This project asks whether a model can find more future vacancies than random selection within that budget. I use the information available for storefronts reported occupied or leased at year-end to predict which locations will be reported vacant the following December 31.

## Data and approach

I used New York City Department of Finance storefront filings and focused on Brooklyn. I matched records across years using the tax lot number, street address, and unit. The model learns from the storefront's prior status, reported construction, and local vacancy patterns. Training and evaluation use storefronts with a uniquely matched next-year status. [NYC Open Data](https://data.cityofnewyork.us/d/92iy-9c3n) · [Data.gov](https://catalog.data.gov/dataset/storefronts-reported-vacant-or-not)

I trained logistic regression and random forest models on earlier years, compared them on the 2023–2024 transition, and selected logistic regression. The final test used the 2024–2025 transition. This time split reflects how the model would be used when the following year's status is still unknown.

## Findings

### The model found 28 vacancies with the 20% review budget

Of the **6,008** Brooklyn storefronts in the final test, **96** were reported vacant at the following year-end. Reviewing the top **1,201** locations by model score found **28** of those vacancies (**29.2% recall**). Reviewing the same number at random would find about **19.2** vacancies on average. The shortlist's **2.3% precision** means that about two to three of every 100 locations on the list became vacant.

![Bar chart showing 28 vacancies found by the model and 19.2 expected under random selection](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%22Model%20ranking%22%2C%22Random%20selection%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B28%2C19.2%5D%2C%22backgroundColor%22%3A%5B%22%23087e83%22%2C%22%2365758b%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Vacancies%20found%20with%20a%2020%25%20review%20budget%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A35%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Vacancies%20found%22%7D%7D%7D%7D%7D)

[Full notebook figure](./figures/03_held_out_model_performance.png)

### A shorter list cuts visits with little change in precision

| Share reviewed | Storefronts reviewed | Vacancies found | Precision |
| --- | ---: | ---: | ---: |
| Top 5% | 300 | 6 | 2.0% |
| Top 10% | 600 | 15 | 2.5% |
| Top 20% | 1,201 | 28 | 2.3% |

Reducing the list from 20% to 10% roughly halved the number of visits. Precision moved from 2.3% to 2.5%, and the shorter list found 13 fewer vacancies in this test.

### A recent vacancy was associated with a higher future vacancy rate

In the training data, storefronts occupied at baseline with a reported vacancy one year earlier had a **6.7%** next-year vacancy rate. The rate was **2.2%** for storefronts also reported occupied one year earlier.

![Next-year vacancy rates of 2.2%, 2.7%, and 6.7% by earlier reported status](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%22Occupied%22%2C%22Unobserved%22%2C%22Vacant%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B2.2%2C2.7%2C6.7%5D%2C%22backgroundColor%22%3A%5B%22%23243b53%22%2C%22%2365758b%22%2C%22%23087e83%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20vacancy%20by%20earlier%20status%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A8%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20vacancy%20%28%25%29%22%7D%7D%7D%7D%7D)

[Full notebook figure](./figures/02_vacancy_by_history.png)

## Takeaway

The ranking could help staff decide where to start, and the low precision makes a small pilot with a random comparison group a sensible first use. The results apply to the storefronts that could be linked across annual filings. Follow-up coverage ranged from **36.0% to 79.7%** across the four modeled cohorts, so the mix of observed storefronts varied by year.

![Cross-year matching coverage from 36.0% to 79.7% across four cohorts](https://quickchart.io/chart?version=4&width=760&height=320&devicePixelRatio=2&format=png&backgroundColor=white&c=%7B%22type%22%3A%22bar%22%2C%22data%22%3A%7B%22labels%22%3A%5B%222021-2022%22%2C%222022-2023%22%2C%222023-2024%22%2C%222024-2025%22%5D%2C%22datasets%22%3A%5B%7B%22data%22%3A%5B69.8%2C36%2C49.3%2C79.7%5D%2C%22backgroundColor%22%3A%5B%22%23087e83%22%2C%22%23087e83%22%2C%22%23087e83%22%2C%22%23087e83%22%5D%2C%22borderRadius%22%3A4%2C%22maxBarThickness%22%3A86%7D%5D%7D%2C%22options%22%3A%7B%22layout%22%3A%7B%22padding%22%3A%7B%22top%22%3A9%2C%22right%22%3A18%7D%7D%2C%22plugins%22%3A%7B%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Next-year%20matching%20coverage%20by%20cohort%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A21%7D%7D%2C%22legend%22%3A%7B%22display%22%3Afalse%7D%2C%22datalabels%22%3A%7B%22anchor%22%3A%22end%22%2C%22align%22%3A%22end%22%2C%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%2C%22weight%22%3A%22bold%22%7D%7D%7D%2C%22scales%22%3A%7B%22x%22%3A%7B%22grid%22%3A%7B%22display%22%3Afalse%7D%2C%22ticks%22%3A%7B%22color%22%3A%22%23243b53%22%2C%22font%22%3A%7B%22size%22%3A14%7D%7D%7D%2C%22y%22%3A%7B%22beginAtZero%22%3Atrue%2C%22max%22%3A100%2C%22title%22%3A%7B%22display%22%3Atrue%2C%22text%22%3A%22Eligible%20storefronts%20matched%20%28%25%29%22%7D%7D%7D%7D%7D)

[Full notebook figure](./figures/01_coverage_and_base_rate.png)

The notebook automatically downloads the Brooklyn records and reproduces the analysis and figures. It also uses the 2025 year-end filings to generate a **2026 vacancy risk shortlist**. That shortlist is a forecast for comparison with future filings once the outcomes are available.
