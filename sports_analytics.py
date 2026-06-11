"""
Sports Performance Analytics Dashboard


Pipeline:
  1. Scrape / load match data
  2. Clean & engineer features
  3. EDA — correlation heatmaps, PCA
  4. Export clean dataset for Tableau dashboard
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from bs4 import BeautifulSoup
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. DATA SCRAPING / LOADING
# ─────────────────────────────────────────────

def scrape_match_data(url: str = None, n_records: int = 50000) -> pd.DataFrame:
    """
    Attempt to scrape match data from a URL.
    Falls back to synthetic 50,000-record dataset for demo.
    """
    if url:
        try:
            print(f"[→] Scraping: {url}")
            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(resp.text, "html.parser")
            table = soup.find("table")
            df = pd.read_html(str(table))[0]
            print(f"[✓] Scraped {len(df)} records")
            return df
        except Exception as e:
            print(f"[!] Scraping failed ({e}) — using synthetic data")

    return generate_synthetic_matches(n_records)


def generate_synthetic_matches(n: int = 50000) -> pd.DataFrame:
    """Generate realistic synthetic match/player stats for demo."""
    np.random.seed(42)
    teams = [
        "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bangalore",
        "Kolkata Knight Riders", "Delhi Capitals", "Rajasthan Royals",
        "Sunrisers Hyderabad", "Punjab Kings"
    ]
    positions = ["Batsman", "Bowler", "All-rounder", "Wicket-keeper"]

    data = {
        "MatchID":        np.arange(1, n + 1),
        "Season":         np.random.choice(range(2010, 2025), n),
        "HomeTeam":       np.random.choice(teams, n),
        "AwayTeam":       np.random.choice(teams, n),
        "PlayerName":     [f"Player_{i % 200}" for i in range(n)],
        "Position":       np.random.choice(positions, n),
        "Runs":           np.random.randint(0, 120, n),
        "BallsFaced":     np.random.randint(1, 120, n),
        "Fours":          np.random.randint(0, 15, n),
        "Sixes":          np.random.randint(0, 10, n),
        "Wickets":        np.random.randint(0, 5, n),
        "EconomyRate":    np.round(np.random.uniform(4.0, 12.0, n), 2),
        "OversBowled":    np.round(np.random.uniform(0, 4.0, n), 1),
        "Catches":        np.random.randint(0, 3, n),
        "RunOuts":        np.random.randint(0, 2, n),
        "DaysBetweenMatches": np.random.randint(1, 14, n),
        "Venue":          np.random.choice(["Home", "Away", "Neutral"], n),
        "Toss":           np.random.choice(["Won", "Lost"], n),
        "Result":         np.random.choice(["Win", "Loss"], n, p=[0.52, 0.48]),
    }
    df = pd.DataFrame(data)
    df.loc[df["HomeTeam"] == df["AwayTeam"], "AwayTeam"] = "Mumbai Indians"
    return df


# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset: remove duplicates, fix types, handle missing values."""
    initial = len(df)
    df = df.drop_duplicates(subset=["MatchID", "PlayerName"], keep="first")
    df = df.dropna(subset=["Runs", "Wickets", "EconomyRate"])
    df["EconomyRate"] = df["EconomyRate"].clip(lower=0, upper=20)
    df["StrikeRate"] = (df["Runs"] / df["BallsFaced"].replace(0, 1)) * 100
    df["StrikeRate"] = df["StrikeRate"].round(2)
    print(f"[✓] Cleaned: {initial} → {len(df)} records (removed {initial - len(df)} rows)")
    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived performance and fatigue indicators."""
    df = df.copy()
    df["BoundaryContribution"] = ((df["Fours"] * 4) + (df["Sixes"] * 6)) / df["Runs"].replace(0, 1)
    df["FatigueFlag"] = (df["DaysBetweenMatches"] <= 2).astype(int)
    df["PerformanceScore"] = (
        df["Runs"] * 1.0 +
        df["Wickets"] * 20 +
        df["Catches"] * 10 +
        df["RunOuts"] * 15 -
        df["EconomyRate"] * 2
    ).round(2)
    df["HighPerformer"] = (df["PerformanceScore"] > df["PerformanceScore"].quantile(0.75)).astype(int)
    df["WinBinary"] = (df["Result"] == "Win").astype(int)
    return df


# ─────────────────────────────────────────────
# 4. ANALYSIS
# ─────────────────────────────────────────────

def correlation_analysis(df: pd.DataFrame):
    """Plot correlation heatmap of numeric features."""
    numeric_df = df.select_dtypes(include=np.number).drop(
        columns=["MatchID"], errors="ignore")
    corr = numeric_df.corr()

    plt.figure(figsize=(14, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.5, annot_kws={"size": 7})
    plt.title("Correlation Heatmap — Player Performance Features", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[✓] Correlation heatmap saved.")


def pca_analysis(df: pd.DataFrame):
    """Run PCA and visualize explained variance + 2D player scatter."""
    features = ["Runs", "StrikeRate", "Wickets", "EconomyRate",
                "PerformanceScore", "BoundaryContribution", "FatigueFlag"]
    X = df[features].dropna()
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    pca = PCA(n_components=min(len(features), 5))
    X_pca = pca.fit_transform(X_sc)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scree plot
    axes[0].bar(range(1, len(pca.explained_variance_ratio_) + 1),
                pca.explained_variance_ratio_ * 100, color="steelblue")
    axes[0].plot(range(1, len(pca.explained_variance_ratio_) + 1),
                 np.cumsum(pca.explained_variance_ratio_) * 100, "ro-")
    axes[0].set_title("PCA — Explained Variance")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Variance Explained (%)")

    # 2D scatter
    sample = pd.DataFrame(X_pca[:2000], columns=[f"PC{i+1}" for i in range(X_pca.shape[1])])
    sample["HighPerformer"] = df["HighPerformer"].iloc[:2000].values
    sns.scatterplot(data=sample, x="PC1", y="PC2", hue="HighPerformer",
                    palette={0: "gray", 1: "gold"}, alpha=0.5, ax=axes[1], s=15)
    axes[1].set_title("PCA — PC1 vs PC2 (High Performer Highlighted)")
    axes[1].legend(title="High Performer", labels=["No", "Yes"])

    plt.tight_layout()
    plt.savefig("outputs/pca_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[✓] PCA analysis saved.")


def win_probability_analysis(df: pd.DataFrame):
    """Bar chart showing win rate by team and toss outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Win rate by team
    win_rate = df.groupby("HomeTeam")["WinBinary"].mean().sort_values()
    win_rate.plot(kind="barh", color="teal", ax=axes[0])
    axes[0].set_title("Win Rate by Home Team")
    axes[0].set_xlabel("Win Rate")

    # Fatigue impact on performance
    fatigue_perf = df.groupby("FatigueFlag")["PerformanceScore"].mean()
    axes[1].bar(["Not Fatigued", "Fatigued"], fatigue_perf.values,
                color=["#2ecc71", "#e74c3c"])
    axes[1].set_title("Avg Performance Score: Fatigued vs Not")
    axes[1].set_ylabel("Performance Score")

    plt.tight_layout()
    plt.savefig("outputs/win_probability_fatigue.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[✓] Win probability & fatigue chart saved.")


def export_for_tableau(df: pd.DataFrame):
    """Export clean dataset for use in Tableau."""
    df.to_csv("outputs/clean_sports_data.csv", index=False)
    print(f"[✓] Exported {len(df)} records to outputs/clean_sports_data.csv (ready for Tableau)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)

    df = scrape_match_data()
    df = clean_data(df)
    df = engineer_features(df)

    print(f"\n[Info] Dataset shape: {df.shape}")
    print(df[["PlayerName", "Runs", "StrikeRate", "PerformanceScore", "FatigueFlag"]].head(5))

    correlation_analysis(df)
    pca_analysis(df)
    win_probability_analysis(df)
    export_for_tableau(df)

    print("\n✅ All outputs saved to /outputs/")
