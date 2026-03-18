# South African Fuel Preference Analysis

Statistical and mathematical modelling of fuel type preference (Petrol vs Diesel) across 10 South African individuals, stratified by income, socio-economic status, vehicle type, and driving behaviour.

---

## Overview

This is the most analytically thorough script in the repository. It goes well beyond descriptive statistics — running inferential tests, building a logistic regression classifier, computing a Fuel Burden Index, and generating a 10-panel visualisation dashboard.

The central question: **what actually predicts whether a South African chooses petrol or diesel?**

Answer: vehicle segment and kilometres driven per month are stronger predictors than income alone.

---

## Dataset

10 individuals across 5 provinces, representative of South Africa's income and occupational spread:

| Name | Province | Occupation | Income (ZAR) | Fuel Type |
|---|---|---|---|---|
| Thabo Mokoena | Gauteng | Software Engineer | R38,000 | Petrol |
| Ayanda Dlamini | KZN | Nurse | R14,500 | Petrol |
| Pieter van Wyk | Western Cape | Farm Owner | R95,000 | Diesel |
| Nomsa Zulu | Limpopo | Teacher | R18,000 | Diesel |
| Rashid Hendricks | Western Cape | Logistics Manager | R52,000 | Diesel |
| Lerato Sithole | Gauteng | Call Centre Agent | R9,800 | Petrol |
| Johan Pretorius | Free State | Retired Farmer | R22,000 | Diesel |
| Zanele Nkosi | Mpumalanga | Domestic Worker | R6,500 | Petrol |
| Priya Naidoo | KZN | Pharmacist | R42,000 | Petrol |
| Sipho Mahlangu | Gauteng | Uber Driver | R11,200 | Petrol |

Split: 6 petrol (60%), 4 diesel (40%)

---

## Analysis Sections

### Section 2 — Descriptive Statistics
Full summary stats (mean, std, min/max, quartiles) for all numeric variables, grouped by fuel type.

### Section 3 — Statistical Tests

| Test | Variables | Purpose |
|---|---|---|
| Mann-Whitney U | Income ~ Fuel Type | Non-parametric income comparison |
| Point-Biserial Correlation | Fuel (binary) ~ Income | Directional income-fuel association |
| Pearson Correlation Matrix | 8 numeric variables | Full cross-variable correlation |
| Chi-Square | Car Segment ~ Fuel Type | Categorical independence test |
| Independent T-Test | Fuel % of income ~ SES group | Burden disparity test |
| Spearman Rank Correlation | Income ~ Fuel Spend | Rank-based association |

### Section 4 — Mathematical Modelling

**Logistic Regression** — predicts fuel type (Diesel=1, Petrol=0) using:
- Monthly income
- SES score (ordinal 1–4)
- Kilometres per month
- Car age (years)

Features standardised with `StandardScaler`. Training accuracy reported at runtime.

**OLS Linear Regression** — `Income → Fuel Spend`
- Model: `FuelSpend = intercept + slope × Income`
- R² reported; every R10,000 income increase adds ~R slope/10,000 per month in fuel spend

**Fuel Burden Index (FBI)** — `FBI = (FuelSpend / Income) × 100`
- > 10%: High burden (red)
- 5–10%: Moderate (orange)
- < 5%: Low (green)

**Cost Efficiency Model** — `ZAR per km = FuelSpend / Km_Per_Month`

### Section 5 — Visualisations (10-panel dashboard)

Saved as `sa_fuel_analysis.png`:

1. Monthly income by individual (coloured by fuel type)
2. Fuel burden (% of income) by SES class
3. Fuel type preference pie chart
4. Income vs fuel spend scatter + OLS regression line
5. Cost per km bar chart (horizontal)
6. Pearson correlation heatmap (8 × 8)
7. SES class vs fuel type grouped bar
8. Monthly km driven boxplot by fuel type
9. Fuel Burden Index per individual
10. Car segment vs fuel type grouped bar

---

## Key Findings

**Finding 1** — 60% petrol, 40% diesel. Matches national SA trends where petrol dominates personal vehicles and diesel dominates working/commercial.

**Finding 2** — Diesel drivers earn more on average, but the driver is occupation and vehicle type, not luxury preference. Farmers, logistics managers, and bakkie owners need diesel functionally.

**Finding 3** — Lower/Working class individuals spend a disproportionate share of income on fuel. Zanele (Domestic Worker) has the highest FBI of any individual in the sample.

**Finding 4** — Vehicle segment is the clearest predictor: every bakkie in the sample runs diesel; every hatchback runs petrol.

**Finding 5** — Income explains a moderate share of fuel spend variance (R² at runtime). Km driven and vehicle type explain the rest.

**Finding 6** — Logistic regression correctly classifies fuel type for the majority of individuals using only 4 features, with km/month and income as the strongest coefficients.

---

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

```bash
python sa_fuel_analysis.py
```

**Output:** `sa_fuel_analysis.png` (160 DPI, 22×28 inch figure)

---

## Structure

```
sa_fuel_analysis.py
├── Section 1: Dataset construction + feature engineering
│   ├── Fuel_Binary (Diesel=1)
│   ├── SES_Score (ordinal)
│   ├── Fuel_Pct_Income (FBI)
│   └── Cost_Per_Km
├── Section 2: Descriptive statistics
├── Section 3: Six inferential statistical tests
├── Section 4: Logistic regression + OLS + FBI + cost model
├── Section 5: 10-panel matplotlib/seaborn dashboard
└── Section 6: Written findings and interpretation
```
Author:
**Retshidistswe sebekedi**
sebekediretshidisitswe@gmail.com
