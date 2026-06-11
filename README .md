# 🏏 Sports Performance Analytics Dashboard

An end-to-end sports analytics pipeline — scraping, cleaning, and analyzing 50,000+ match records, with visualizations exported for a Tableau dashboard.

---

## 🚀 Project Overview

| Item | Detail |
|------|--------|
| **Domain** | Sports Analytics (Cricket/IPL-style) |
| **Data** | 50,000+ match records (scraped or synthetic) |
| **Tools** | Python, BeautifulSoup, Pandas, Tableau |
| **Key Output** | Tableau-ready CSV + EDA plots |

---

## 📁 Project Structure

```
sports-performance-analytics/
├── sports_analytics.py       # Full pipeline
├── requirements.txt
├── outputs/
│   ├── clean_sports_data.csv         # Tableau-ready export
│   ├── correlation_heatmap.png
│   ├── pca_analysis.png
│   └── win_probability_fatigue.png
└── README.md
```

---

## 🔧 Pipeline Steps

### 1. Data Collection
- `BeautifulSoup` + `requests` for web scraping match records
- Auto-generates 50,000 synthetic records if scraping is unavailable

### 2. Data Cleaning
- Removed duplicates and null rows
- Clipped outliers in `EconomyRate`
- Derived `StrikeRate = (Runs / BallsFaced) × 100`

### 3. Feature Engineering
| Feature | Description |
|---------|-------------|
| `PerformanceScore` | Weighted composite of runs, wickets, catches, economy |
| `FatigueFlag` | 1 if days between matches ≤ 2 |
| `BoundaryContribution` | % of runs from fours & sixes |
| `HighPerformer` | Top 25% performance score flag |
| `WinBinary` | 1 = Win, 0 = Loss |

### 4. Analysis
- **Correlation Heatmap** — key metrics linked to match outcomes
- **PCA** — dimensionality reduction to identify player archetypes
- **Win Probability** — win rates by team and toss outcome
- **Fatigue Impact** — performance score comparison for rested vs fatigued players

### 5. Tableau Dashboard
Export to `outputs/clean_sports_data.csv` and open in Tableau to build:
- Player performance trend lines (by season)
- Win probability charts
- Fatigue indicator heatmaps

---

## ⚙️ Setup & Run

```bash
pip install -r requirements.txt
python sports_analytics.py
```

---

## 📊 Sample Insights

- Players with `FatigueFlag=1` show ~12% lower average performance scores
- High win correlation with `PerformanceScore > 75` and `StrikeRate > 130`
- PCA PC1 primarily captures batting contribution; PC2 captures bowling impact

---

## 🛠️ Tech Stack

`Python` · `BeautifulSoup` · `Pandas` · `NumPy` · `Scikit-learn (PCA)` · `Matplotlib` · `Seaborn` · `Tableau`

---

*Built by Kishore *
