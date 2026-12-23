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
indiv['postal_code'].nunique() # 3648 unique
# %%
(indiv["postal_code"].isna()).sum() # 350 nulls

# %%
"Personal Info - DATE OF BIRTH ------------------------------ "

# %%
"Personal Info - GENDER ------------------------------------- "

# %%
"Personal Info - MARITAL STATUS ----------------------------- "

# %%
"Personal Info - OCCUPATION CODE ---------------------------- "

# %%
"Account Info - ONBOARD DATE -------------------------------- "

# %%
"Account Info - ANNUAL INCOME ------------------------------- "