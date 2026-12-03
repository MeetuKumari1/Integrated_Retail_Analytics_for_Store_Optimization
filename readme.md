# Integrated Retail Analytics for Store Optimization and Demand Forecasting

An end-to-end machine learning and retail analytics pipeline designed to detect operational sales anomalies, segment stores by behavioral profiles, infer cross-department demand affinities, and forecast weekly sales across **45 stores** and **99 departments** (**421,570 weekly records**).

---

## 📌 Project Overview

Retailers operating across diverse store formats and regions face continuous trade-offs between overstocking (tying up working capital and forcing margin-eroding markdowns) and understocking during peak holiday weeks. This project integrates statistical decomposition, unsupervised clustering, association rule mining, and gradient-boosted time-series forecasting to turn raw POS and macroeconomic data into actionable merchandising and inventory decisions.

---

## 🗄️ Dataset Architecture

| File | Granularity | Records | Key Features |
| :--- | :--- | :--- | :--- |
| **stores data-set.csv** | Store | 45 | Store (1–45), Type (A, B, C), Size (sq. ft.) |
| **Features data set.csv** | Store × Week | 8,190 | Temperature, Fuel_Price, MarkDown1–MarkDown5, CPI, Unemployment, IsHoliday |
| **sales data-set.csv** | Store × Dept × Week | 421,570 | Store, Dept, Date (DD/MM/YYYY), Weekly_Sales, IsHoliday |

---

## 📂 Repository Structure

```text
Integrated_Retail_Analytics_for_Store_Optimization/
├── notebook/
│   └── integrated_retail_analytics_for_store_optimization_and_demand_forecasting.ipynb
├── reports/
│   └── Integrated_Retail_Analytics_Capstone_Report.pdf
├── data/                        # Place raw CSV files here to run
│   ├── stores data-set.csv
│   ├── Features data set.csv
│   └── sales data-set.csv
└── README.md
```

---

## ⚙️ Methodology & Pipeline

### Data Preprocessing & Leakage-Free Feature Engineering
* Parsed `DD/MM/YYYY` dates strictly and merged relational tables without duplicate holiday columns.
* Engineered binary availability flags (`Has_MarkDown1`–`Has_MarkDown5`) prior to zero-imputation to preserve structural missingness prior to November 2011.
* Created explicit indicators for major retail peaks (Super Bowl, Labor Day, Thanksgiving, Christmas) and vectorized autoregressive lags (`Lag_1`, `Lag_2`, `Lag_4`, `Lag_52`) plus 4-week rolling statistics on pre-shifted sales.

### Two-Stage Anomaly Detection
* Isolated negative `Weekly_Sales` records (`Is_Return`) as reverse-logistics return events.
* Applied robust STL Decomposition (period=52) at the store level to detect residual shocks exceeding $\pm 3\sigma$, alongside a multivariate Isolation Forest (contamination=0.01) to separate expected holiday spikes from non-holiday operational disruptions.

### Store Behavioral Segmentation
* Clustered the 45 stores using K-Means across Size, Mean_Sales, Sales_Volatility, Holiday_Lift, and Total_Markdown, validated via Silhouette Score and Davies–Bouldin Index across $k = 2 \dots 6$.

### Department-Level Market Basket Analysis
* Modeled each (Store, Date) week as a market basket, binarizing departments exceeding their 75th percentile sales threshold, and mined co-surging department rules via FP-Growth (`min_support=0.15`, `max_len=3`, `lift > 1.3`).

### Global Demand Forecasting (LightGBM & WMAE)
* Trained a global LightGBM Regressor with native categorical handling for Store and Dept over a strict chronological split (final 20 weeks held out for out-of-time validation).
* Evaluated using Walmart's official Weighted Mean Absolute Error (WMAE), assigning a 5x penalty weight to holiday weeks.

---

## 📊 Key Results & Strategic Recommendations

* **Demand Forecasting:** Reduced validation WMAE from `[1,760.97]` (Seasonal Naive Lag_52 baseline) to `[1,351.38]` (`[23.26%]` error reduction).
* **Store Segmentation ($k=3$):** Achieved a Silhouette Score of `[0.445]`, segmenting stores into High-Volume Flagships, Holiday-Sensitive Mid-Tier Stores, and Steady Neighborhood Convenience Stores.
* **Cross-Merchandising:** Discovered `[5218]` high-affinity department surge rules (Lift > 1.3), guiding adjacent end-cap displays and synchronized warehouse replenishment.
* **Inventory & Markdown Strategy:** Recommended pre-staging holiday safety stock 2–3 weeks prior to Weeks 6, 36, 47, and 51–52 for high-lift clusters while concentrating promotional markdown budgets on price-elastic flagship locations.

---

## 🛠️ Tech Stack & Installation

* **Language:** Python 3.10+
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `mlxtend`, `lightgbm`, `matplotlib`, `seaborn`
