# ============================================================
# EDA (Flood Dataset)
# 1) Descriptive Statistics
# 2) Correlation Heatmap
# 3) Histograms 
# 4) Boxplots
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

# ============================================================
# Load Dataset
# ============================================================
df = pd.read_csv("flood.csv")

FEATURES = [
    "MonsoonIntensity","TopographyDrainage","RiverManagement","Deforestation",
    "Urbanization","ClimateChange","DamsQuality","Siltation",
    "AgriculturalPractices","Encroachments","IneffectiveDisasterPreparedness",
    "DrainageSystems","CoastalVulnerability","Landslides","Watersheds",
    "DeterioratingInfrastructure","PopulationScore","WetlandLoss",
    "InadequatePlanning","PoliticalFactors"
]
TARGET = "FloodProbability"
ALL_COLS = FEATURES + [TARGET]

# ============================================================
# 1) Descriptive Statistics
# ============================================================
print("\n=========================")
print("Descriptive Statistics")
print("=========================\n")

describe_df = df[ALL_COLS].describe().round(2).T
print(describe_df)

# ============================================================
# 2) DataFrame info
# ============================================================
print(dataframe_info := df.info())

# ============================================================
# 2) Correlation Heatmap
# ============================================================
corr_matrix = df[ALL_COLS].corr(method="pearson").round(2)

plt.figure(figsize=(14, 10))
sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    center=0,
    annot=True,
    linewidths=0.3,
    linecolor="white"
)

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.title("Correlation Heatmap (All Variables)")
plt.tight_layout()
plt.show()

def chunk_list(lst, chunk_size=4):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

# ============================================================
# 3) Histograms
# ============================================================
for fig_idx, cols_chunk in enumerate(chunk_list(ALL_COLS, 4), start=1):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, cols_chunk):
        data = df[col]

        if col != TARGET:
            bins = np.arange(data.min(), data.max() + 2)
            ax.set_xticks(np.arange(int(data.min()), int(data.max()) + 1, 1))
        else:
            bins = 20

        ax.hist(data, bins=bins, edgecolor="black", alpha=0.7)
        ax.set_title(f"Histogram: {col}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")

    for ax in axes[len(cols_chunk):]:
        ax.axis("off")

    fig.suptitle(f"Histograms", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# ============================================================
# 4) Boxplots
# ============================================================
for fig_idx, cols_chunk in enumerate(chunk_list(ALL_COLS, 4), start=1):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    axes = axes.flatten()

    for ax, col in zip(axes, cols_chunk):
        sns.boxplot(x=df[col], ax=ax)
        ax.set_title(f"Boxplot: {col}")
        ax.set_xlabel(col)

        max_val = int(df[col].max())
        ax.set_xticks(np.arange(0, max_val + 2, 2))

    for ax in axes[len(cols_chunk):]:
        ax.axis("off")

    fig.suptitle(f"Boxplots", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()

