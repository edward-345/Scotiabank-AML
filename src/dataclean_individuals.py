"""Data processing and cleaning for kyc_individual.csv"""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent.parent / "task2-data"

data = pd.read_csv(DATA / 'kyc_individual.csv')
print(data.head())
print(data.shape) # (5000, 13)