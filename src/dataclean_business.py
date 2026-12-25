"""Data processing and cleaning for kyc_smallbusiness.csv"""
# %%
from pathlib import Path
import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "task2-data"
today = pd.Timestamp("2026-12-22") # same reference date as individual

biz = pd.read_csv(DATA / 'kyc_smallbusiness.csv')
print(biz.head())
print(biz.shape) # (5000, 12)

# %%
"""Null Counts Overall"""
biz.isnull().sum()

# %%
"""Variable Types"""
biz.info()
# All str except industry_code, employee_count, annual_sales_cad are float64

# %%
"""Summary Stats"""
biz.describe()

# %%
"""Geographical Info - PROVINCE --------------------------------------- """
(biz["province"].isna()).sum() # 17 nulls

# %%
province_counts = pd.DataFrame({
    "count": biz["province"].value_counts(dropna=False),
    "pct": biz["province"].value_counts(normalize=True,dropna=False)*100
}).round(2)
province_counts

# %%
biz["province"].value_counts().plot(kind="barh")
plt.title("Businesses by Province")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# %%
"""Geographical Info - CITY ------------------------------------------- """
biz["city"].value_counts(dropna=False)

# %%
print(biz['city'].nunique())
# 45 unique cities
# %%
city_counts = pd.DataFrame({
    "count": biz["city"].value_counts(dropna=False),
    "pct": biz["city"].value_counts(normalize=True,dropna=False)*100
}).round(2)
city_counts

# %%
"""Geographical Info - POSTAL CODE ------------------------------------ """
biz["postal_code"] = biz["postal_code"].str.upper().str.replace(" ", "", regex=False)
biz['postal_code'].nunique() # 4031 unique
# %%
(biz["postal_code"].isna()).sum() # 341 are null

# %%
dupes_grouped = ( # one row per postal code with client ids
    biz.groupby("postal_code")["client_id"]
    .agg(n_copies="size", client_ids=list)
    .query("n_copies > 1")
    .sort_values("n_copies", ascending=False)
)
dupes_grouped 
# %%
dupes = ( # one row per client 
    biz.dropna(subset=["postal_code"])
    .assign(n_copies=lambda d: d.groupby("postal_code")["client_id"].transform("size"))
    .query("n_copies > 1")
    .sort_values(["n_copies", "postal_code"], ascending=[False, True])
    [["postal_code", "n_copies", "client_id"]]
)
dupes

# %%
"""Account Info - ONBOARD DATE ---------------------------------------- """
# Convert to date time
biz["onboard_date"] = pd.to_datetime(biz["onboard_date"], format="%Y-%m-%d")
# Make account age column
biz["account_age"] = (today - biz["onboard_date"]).dt.days//365.25

# %%
biz["account_age"].describe()
# %%
biz["account_age"].plot(kind="hist",
                  bins=range(0,27,1),edgecolor='black')
plt.title("Client Account Age Distribution")
plt.xlabel("Account Age in Years")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# %%
"""Business Info - EST. DATE ------------------------------------------- """
# Convert to date time
biz["established_date"] = pd.to_datetime(biz["established_date"], format="%Y-%m-%d")
# make age column 
today = pd.Timestamp("2026-12-22")   # or the dataset's snapshot date, if the datathon gives one
biz["biz_age"] = (today - biz["established_date"]).dt.days // 365.25

# %%
biz["biz_age"].describe()
# %%
biz["biz_age"].plot(kind="hist",
                  bins=range(0,50,2),edgecolor='black')
plt.title("Business Age distribution")
plt.xlabel("Business Age in Years")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
# %%
"""Business Info - INDUSTRY CODE -------------------------------------- """
# industry_code loads as float (2382.0) because of its NaNs; turn it back into 4-digit text ("2382") to match NAICS
biz["industry_code"] = pd.to_numeric(biz["industry_code"]).astype("Int64").astype("string")

NAICS_URL = "https://www.statcan.gc.ca/en/statistical-programs/document/naics-scian-2022-structure-v1-eng.csv"
NAICS_PATH = DATA / "naics2022_structure.csv"  # local copy; *.csv is gitignored

# Download from StatCan only the first time, then reuse the local copy
if not NAICS_PATH.exists():
    pd.read_csv(NAICS_URL, dtype=str, encoding="utf-8-sig").to_csv(NAICS_PATH, index=False)
naics = pd.read_csv(NAICS_PATH, dtype=str, encoding="utf-8-sig")

# 4-digit codes are NAICS "Industry group"s (e.g. 7225 Restaurants and other eating places)
group = naics[naics["Hierarchical structure"] == "Industry group"][["Code", "Class title"]]
group.columns = ["industry_code", "industry_title"]
group["industry_code"] = group["industry_code"].astype("string")

# Drop any existing title column first so re-running this cell doesn't create _x/_y duplicates
biz = (
    biz.drop(columns="industry_title", errors="ignore")
    .merge(group, on="industry_code", how="left")
)
# %%
# NAICS sector = first 2 digits of the industry code (e.g. 7225 -> 72 "Accommodation and food services")
# Some sectors span a range of codes (31-33 Manufacturing, 44-45 Retail, 48-49 Transportation), so expand those
sectors = naics[naics["Hierarchical structure"] == "Sector"].set_index("Code")["Class title"]
sector_by_prefix = {}
for code, title in sectors.items():
    lo, _, hi = code.partition("-")
    for prefix in range(int(lo), int(hi or lo) + 1):
        sector_by_prefix[str(prefix)] = title

biz["naics_sector"] = biz["industry_code"].str[:2].map(sector_by_prefix)
biz["naics_sector"].value_counts(dropna=False)

# %%
sector_counts = biz["naics_sector"].fillna("Missing").value_counts()
sector_counts.index = [textwrap.fill(s, 40) for s in sector_counts.index]  # wrap long names onto a second line

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.barh(sector_counts.index[::-1], sector_counts.values[::-1], color="#257de0", height=0.7)
ax.bar_label(bars, padding=3, fontsize=8, color="#444444")
ax.set_title("Businesses by NAICS sector", loc="left")
ax.set_xlabel("Businesses")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=8, length=0)
ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# %%
"""INDUSTRY CODE TITLES"""
biz["industry_title"].value_counts(dropna=False)
#print(biz["industry_title"].value_counts(dropna=False).to_string())
# %%
TOP_N, MAX_LEN = 20, 45

def shorten(s, n=MAX_LEN):
    return s if len(s) <= n else s[: n - 1].rstrip(" ,-") + "…"

counts = biz["industry_title"].fillna("Missing").value_counts()
top = counts.head(TOP_N)
top[f"Other ({len(counts) - TOP_N} industries)"] = counts.iloc[TOP_N:].sum()
top.index = [shorten(t) for t in top.index]

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(top.index[::-1], top.values[::-1], color="#257de0", height=0.7)
ax.bar_label(bars, padding=3, fontsize=8, color="#444444")   # count at the end of each bar
ax.set_title(f"Business industries (top {TOP_N})", loc="left")
ax.set_xlabel("Businesses")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=8, length=0)
ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# %%
"""Business Info - EMPLOYEE COUNT ------------------------------------- """


"""Business Info - ANNUAL SALES CAD ----------------------------------- """

# %%
