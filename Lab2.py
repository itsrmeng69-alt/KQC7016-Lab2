import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# =========================
# KQC7016 - Lab 2 (EDA)
# Asia-focused version
# =========================

OUTPUT_DIR = "lab2_outputs_asia"
os.makedirs(OUTPUT_DIR, exist_ok=True)

possible_files = [
    "WorldEnergy_Asia.csv",
    "WorldEnergy_Asia.xls",
    "WorldEnergy_Asia.xlsx",
]

input_file = None
for f in possible_files:
    if os.path.exists(f):
        input_file = f
        break

if input_file is None:
    raise FileNotFoundError("Cannot find WorldEnergy_Asia.csv / .xls / .xlsx in the current folder.")

if input_file.endswith(".csv"):
    df = pd.read_csv(input_file)
else:
    df = pd.read_excel(input_file)

print("Dataset loaded successfully.")
print(f"Input file: {input_file}")
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values (top 20):")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\nBasic info:")
df.info()

numeric_df = df.select_dtypes(include=[np.number]).copy()

print("\nDescriptive statistics:")
print(numeric_df.describe())

selected_cols = [
    "country",
    "year",
    "gdp",
    "primary_energy_consumption",
    "per_capita_electricity",
    "renewables_share_energy",
    "fossil_share_energy",
    "greenhouse_gas_emissions",
    "electricity_generation",
    "energy_per_capita",
]

available_cols = [c for c in selected_cols if c in df.columns]
eda_df = df[available_cols].copy()

print("\nSelected columns for EDA:")
print(eda_df.columns.tolist())

sns.set(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# Plot 1: Histogram
if "primary_energy_consumption" in eda_df.columns:
    temp = eda_df[["primary_energy_consumption"]].dropna()
    if not temp.empty:
        plt.figure(figsize=(8, 5))
        sns.histplot(temp["primary_energy_consumption"], bins=30, kde=True)
        plt.title("Distribution of Primary Energy Consumption in Asia")
        plt.xlabel("Primary Energy Consumption")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "plot1_hist_primary_energy_asia.png"))
        plt.close()

# Plot 2: Line plot
if {"year", "primary_energy_consumption"}.issubset(eda_df.columns):
    temp = eda_df[["year", "primary_energy_consumption"]].dropna()
    if not temp.empty:
        yearly_avg = temp.groupby("year", as_index=False)["primary_energy_consumption"].mean()
        plt.figure(figsize=(9, 5))
        sns.lineplot(data=yearly_avg, x="year", y="primary_energy_consumption")
        plt.title("Average Primary Energy Consumption in Asia by Year")
        plt.xlabel("Year")
        plt.ylabel("Average Primary Energy Consumption")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "plot2_line_yearly_avg_energy_asia.png"))
        plt.close()

# Plot 3: Scatter plot
if {"gdp", "primary_energy_consumption"}.issubset(eda_df.columns):
    temp = eda_df[["gdp", "primary_energy_consumption"]].dropna()
    if not temp.empty:
        temp = temp[(temp["gdp"] > 0) & (temp["primary_energy_consumption"] > 0)]
        if len(temp) > 2000:
            temp = temp.sample(2000, random_state=42)
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=temp, x="gdp", y="primary_energy_consumption", alpha=0.6)
        plt.title("GDP vs Primary Energy Consumption in Asia")
        plt.xlabel("GDP")
        plt.ylabel("Primary Energy Consumption")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "plot3_scatter_gdp_vs_energy_asia.png"))
        plt.close()

# Plot 4: Bar plot
if {"country", "year", "electricity_generation"}.issubset(eda_df.columns):
    temp = eda_df[["country", "year", "electricity_generation"]].dropna()
    if not temp.empty:
        latest_year = temp["year"].max()
        latest_df = temp[temp["year"] == latest_year].copy()
        latest_df = latest_df.sort_values("electricity_generation", ascending=False).head(10)
        if not latest_df.empty:
            plt.figure(figsize=(10, 5))
            sns.barplot(data=latest_df, x="country", y="electricity_generation")
            plt.title(f"Top 10 Asian Countries by Electricity Generation ({int(latest_year)})")
            plt.xlabel("Country")
            plt.ylabel("Electricity Generation")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "plot4_bar_top10_electricity_generation_asia.png"))
            plt.close()

# Plot 5: Heatmap
heatmap_cols = [
    c for c in [
        "gdp",
        "primary_energy_consumption",
        "per_capita_electricity",
        "renewables_share_energy",
        "fossil_share_energy",
        "greenhouse_gas_emissions",
        "electricity_generation",
        "energy_per_capita",
    ]
    if c in eda_df.columns
]

if len(heatmap_cols) >= 3:
    temp = eda_df[heatmap_cols].dropna()
    if not temp.empty:
        corr = temp.corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Heatmap of Selected Energy Variables in Asia")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "plot5_heatmap_correlation_asia.png"))
        plt.close()

summary_lines = []
summary_lines.append("KQC7016 Lab 2 - EDA Summary (Asia)")
summary_lines.append("=" * 45)
summary_lines.append(f"Input file: {input_file}")
summary_lines.append(f"Dataset shape: {df.shape}")
summary_lines.append("\nSelected EDA columns:")
summary_lines.extend(eda_df.columns.tolist())
summary_lines.append("\nSuggested project type:")
summary_lines.append("- Asia-focused energy consumption and electricity trend analysis project")
summary_lines.append("\nSuggested type of data analytics:")
summary_lines.append("- Descriptive analytics")
summary_lines.append("- Diagnostic analytics")
summary_lines.append("- Predictive analytics can be mentioned as a future extension")
summary_lines.append("\nImportant reminder:")
summary_lines.append("- For each graph, write 1-2 sentences about your observation.")

with open(os.path.join(OUTPUT_DIR, "lab2_summary_asia.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("\nAll done.")
print(f"Please check the folder: {OUTPUT_DIR}")
print("Generated files:")
for file_name in os.listdir(OUTPUT_DIR):
    print("-", file_name)
