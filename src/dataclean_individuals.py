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

# %%
"Personal Info - OCCUPATION CODE ---------------------------- "

# %%
"Account Info - ONBOARD DATE -------------------------------- "

# %%
"Account Info - ANNUAL INCOME ------------------------------- "