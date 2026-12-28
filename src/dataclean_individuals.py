"""Data processing and cleaning for kyc_individual.csv"""
# %%
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "task2-data"

indiv = pd.read_csv(DATA / 'kyc_individual.csv')
print(indiv.head())
print(indiv.shape) # (5000, 13)

# %%
indiv.isnull().sum()
# client_id, name, country, dob all have no nulls
# roughly half dont have an additional note

# %%
indiv.info()
# all str execept annual_income_cad
# should check which ones can be reasonably converted to factor

# %%
"""Summary stats"""
indiv.describe()

# %%
"""Geographical features - COUNTRY ------------------------ """
# country
indiv["country"].nunique()
# %%
indiv["country"].value_counts()
# %%
(indiv["country"] != "CA").sum()
# All countries are "CA" so meaningless
# %%
(indiv["country"].isna()).sum()
"""country is all 'CA' and has no nulls, meaningless"""


# %%
"""Gepgraphical features - PROVINCE ------------------------ """
# 19 of them are null
(indiv["province"].isna()).sum()
# %%
province_counts = pd.DataFrame({
    "count": indiv["province"].value_counts(dropna=False),
    "pct": indiv["province"].value_counts(normalize=True,dropna=False) * 100,
}).round(2)
province_counts
# consider combining NT, YT, NU
# %%
indiv["province"].value_counts().plot(kind="barh")
plt.title("Clients by Province")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# %%
"Geographical Features - CITY ------------------------------ "
indiv["city"].value_counts(dropna=False)
#%%
print(indiv['city'].nunique())
# 48 unique cities
# %%
city_counts = pd.DataFrame({
    "count": indiv["city"].value_counts(dropna=False),
    "pct": indiv["city"].value_counts(normalize=True,dropna=False)*100
}).round(2)
city_counts

# %%
"Geographical Features - POSTAL CODE ------------------------ "
indiv["postal_code"] = indiv["postal_code"].str.upper().str.replace(" ", "", regex=False)
indiv['postal_code'].nunique() # 3633 unique
# %%
(indiv["postal_code"].isna()).sum() # 350 nulls
# %%
dupes_grouped = ( # one row per postal code with client ids
    indiv.groupby("postal_code")["client_id"]
    .agg(n_copies="size", client_ids=list)
    .query("n_copies > 1")
    .sort_values("n_copies", ascending=False)
)
dupes_grouped # 855 rows
# %%
dupes = ( # one row per client 
    indiv.dropna(subset=["postal_code"])
    .assign(n_copies=lambda d: d.groupby("postal_code")["client_id"].transform("size"))
    .query("n_copies > 1")
    .sort_values(["n_copies", "postal_code"], ascending=[False, True])
    [["postal_code", "n_copies", "client_id"]]
)
dupes # 1872 rows
"""Look into clustering postal codes"""


# %%
"Personal Info - DATE OF BIRTH ------------------------------ "
# Convert to date time
indiv["dob"] = pd.to_datetime(indiv["dob"], format="%Y-%m-%d")
# make age column 
today = pd.Timestamp("2026-12-22")   # or the dataset's snapshot date, if the datathon gives one
indiv["age"] = (today - indiv["dob"]).dt.days // 365.25

# %%
indiv["age"].describe()
# %%
indiv["age"].plot(kind="hist",
                  bins=range(15,105,5),edgecolor='black')
plt.title("Client age distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


 # %%
"Personal Info - GENDER ------------------------------------- "
# Converting to categorical
indiv["gender"] = indiv["gender"].astype("category")

gender_count = pd.DataFrame({
    "count": indiv["gender"].value_counts(dropna=False),
    "pct": indiv["gender"].value_counts(normalize=True, dropna=False)*100
}).round(2)
gender_count

# %%
indiv["gender"].value_counts(dropna=False).plot(kind="pie",autopct="%1.1f%%")
plt.title("Client Gender Distribution")
plt.ylabel("")
plt.show()


# %%
"Personal Info - MARITAL STATUS ----------------------------- "
indiv["marital_status"].value_counts(dropna=False)
# no standardizing needed it seems
# %%
indiv["marital_status"].value_counts(dropna=False).plot(kind="bar")
plt.title("Client Marital Status Distribution")
plt.ylabel("Count")
plt.xlabel("Marital Status")
plt.show()


# %%
"Personal Info - OCCUPATION CODE ---------------------------- "
NOC_URL = "https://www.statcan.gc.ca/sites/default/files/documents/2026-11/NOC-CNP-2026-V1-Structure.csv"
NOC_PATH = DATA / "noc2026_structure.csv"  # local copy; *.csv is gitignored

# Download from StatCan only the first time, then reuse the local copy
if not NOC_PATH.exists():
    pd.read_csv(NOC_URL, dtype=str, encoding="utf-8-sig").to_csv(NOC_PATH, index=False)
noc = pd.read_csv(NOC_PATH, dtype=str, encoding="utf-8-sig")

minor = noc[noc["Hierarchical structure"] == "Minor Group"][["Code", "Class title"]]
minor.columns = ["occupation_code", "occupation_title"]

# Drop any existing title column first so re-running this cell doesn't create _x/_y duplicates
indiv = (
    indiv.drop(columns="occupation_title", errors="ignore")
    .merge(minor, on="occupation_code", how="left")
)
# %%
indiv["occupation_title"] = indiv["occupation_title"].fillna(
    indiv["occupation_code"].str.title()   # "RETIRED" -> "Retired"
)
# %%
# NOC broad category = first digit of the occupation code (e.g. 6531 -> 6 "Sales and service occupations")
broad = noc[noc["Hierarchical structure"] == "Broad Category"].set_index("Code")["Class title"]
is_noc = indiv["occupation_code"].str.isdigit().fillna(False)

indiv["noc_broad_category"] = (
    indiv["occupation_code"].str[0].map(broad)
    .where(is_noc, indiv["occupation_code"].str.title())   # keep Retired / Unemployed / Student as their own groups
)
indiv["noc_broad_category"].value_counts(dropna=False)

# %%
import re
import textwrap

def short_broad(s):
    """'Occupations in art, culture...' -> 'Art, culture...'; drops the trailing 'occupations' wording"""
    s = re.sub(r"^Occupations in ", "", s)
    s = re.sub(r" (and related )?occupations$", "", s)
    return textwrap.fill(s[0].upper() + s[1:], 40)  # wrap anything still long onto a second line

broad_counts = indiv["noc_broad_category"].fillna("Missing").value_counts()
broad_counts.index = [short_broad(s) for s in broad_counts.index]

fig, ax = plt.subplots(figsize=(9, 6.5))
bars = ax.barh(broad_counts.index[::-1], broad_counts.values[::-1], color="#257de0", height=0.7)
ax.bar_label(bars, padding=3, fontsize=8, color="#444444")
ax.set_title("Clients by NOC broad occupation category", loc="left")
ax.set_xlabel("Clients")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=8, length=0)
ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()


# %%
indiv["occupation_title"].value_counts(dropna=False)
#print(indiv["occupation_title"].value_counts(dropna=False).to_string())
# %%
TOP_N, MAX_LEN = 20, 45

def shorten(s, n=MAX_LEN):
    return s if len(s) <= n else s[: n - 1].rstrip(" ,-") + "…"

counts = indiv["occupation_title"].fillna("Missing").value_counts()
top = counts.head(TOP_N)
top[f"Other ({len(counts) - TOP_N} occupations)"] = counts.iloc[TOP_N:].sum()
top.index = [shorten(t) for t in top.index]

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(top.index[::-1], top.values[::-1], color="#257de0", height=0.7)
ax.bar_label(bars, padding=3, fontsize=8, color="#444444")   # count at the end of each bar
ax.set_title(f"Client occupations (top {TOP_N})", loc="left")
ax.set_xlabel("Clients")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=8, length=0)
ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# %%
"Account Info - ONBOARD DATE -------------------------------- "
# Convert to date time
indiv["onboard_date"] = pd.to_datetime(indiv["onboard_date"], format="%Y-%m-%d")
# Make account age column
indiv["account_age"] = (today - indiv["onboard_date"]).dt.days//365.25

# %%
indiv["account_age"].describe()
# %%
indiv["account_age"].plot(kind="hist",
                  bins=range(0,27,1),edgecolor='black')
plt.title("Client Account Age Distribution")
plt.xlabel("Account Age in Years")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# %%
"Account Info - ANNUAL INCOME ------------------------------- "
indiv["annual_income_cad"].describe()
# %%
indiv["annual_income_cad"].plot(kind="hist",
                                bins=range(0,500000,20000),edgecolor="black")
plt.title("Client Annual Income Distribution")
plt.xlabel("Annual Income in CAD")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# %%
"""Income: main body (<= $200k) and the long tail (> $200k) plotted separately"""
CUTOFF = 200_000
income = indiv["annual_income_cad"].dropna()
body = income[income <= CUTOFF]
tail = income[income > CUTOFF]

# Main histogram; $10k bins: incomes are heavily rounded to $10k (and $5k), so narrower bins just show spikes
body.plot(kind="hist", bins=range(0, CUTOFF + 10000, 10000), edgecolor="black")
plt.title(f"Client Annual Income up to ${CUTOFF:,}\n({len(body)} clients; {len(tail)} above ${CUTOFF:,} not shown)")
plt.xlabel("Annual Income in CAD")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# %%
# Tail: too few clients for a histogram, so show each one as a dot
rng = np.random.default_rng(0)  # small fixed vertical jitter so overlapping incomes stay visible
plt.figure(figsize=(8, 2.5))
plt.scatter(tail, rng.uniform(-0.2, 0.2, len(tail)), s=40, alpha=0.7, edgecolor="black")
plt.yticks([])
plt.ylim(-1, 1)
plt.title(f"Clients with Annual Income above ${CUTOFF:,} (n = {len(tail)})")
plt.xlabel("Annual Income in CAD")
plt.gca().xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("${x:,.0f}"))
plt.tight_layout()
plt.show()

tail.sort_values().value_counts(sort=False)  # exact values and how many clients have each

"""
- Basic summary statistics and plots have been made for most columns.
- client_id, name, country have been left alone due to redundancies/ninformative
- additional_notes will use vector embeddings later on
- Decide how to change variable types
- Need to organize postal codes (likely by clustering)
"""

# %%
indiv.to_pickle(DATA / "indiv_clean.pkl")
# %%
