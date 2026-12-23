"""Data processing and cleaning for kyc_smallbusiness.csv"""
# %%
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent.parent / "task2-data"

data = pd.read_csv(DATA / 'kyc_smallbusiness.csv')
print(data.head())
print(data.shape) # (5000, 12)
# %%
