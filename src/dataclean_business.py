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


"""Business Info - EMPLOYEE COUNT ------------------------------------- """


"""Business Info - ANNUAL SALES CAD ----------------------------------- """

# %%
