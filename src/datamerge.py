"""Build client-level tables: one row per client = KYC profile + transaction summary columns"""
# %%
from pathlib import Path
import re

import pandas as pd

DATA = Path(__file__).parent.parent / "task2-data"

indiv = pd.read_pickle(DATA / "indiv_clean.pkl")
biz = pd.read_pickle(DATA / "biz_clean.pkl")
txn = pd.read_pickle(DATA / "transactions_long.pkl")
print(indiv.shape, biz.shape, txn.shape)  # (5000, 17) (5000, 16) (60234, 12)

# %%
"""Pivot transactions to one row per client --------------------------- """
# One column per channel x direction x stat, e.g. "wire_international_D_total".
# Direction: C = credit, D = debit (read as money in / money out, the usual bank statement convention).
STATS = ["total", "count", "max", "min"]

def slug(s):
    """'wire - international' -> 'wire_international', 'Other payments' -> 'other_payments'"""
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

txn["channel_slug"] = txn["channel"].map(slug)

wide = txn.pivot(index="client_id", columns=["channel_slug", "direction"], values=STATS)
wide = wide.reorder_levels([1, 2, 0], axis=1).sort_index(axis=1)  # group columns by channel, then direction
wide.columns = [f"{ch}_{d}_{stat}" for ch, d, stat in wide.columns]

# No activity in a channel: total and count are truly 0; max and min stay missing (there was no transaction)
zero_cols = [c for c in wide.columns if c.endswith(("_total", "_count"))]
wide[zero_cols] = wide[zero_cols].fillna(0)
count_cols = [c for c in wide.columns if c.endswith("_count")]
wide[count_cols] = wide[count_cols].astype(int)

# Combined columns across all channels
credit_total = [c for c in wide.columns if c.endswith("_C_total")]
debit_total = [c for c in wide.columns if c.endswith("_D_total")]
wide["all_C_total"] = wide[credit_total].sum(axis=1)
wide["all_D_total"] = wide[debit_total].sum(axis=1)
wide["all_C_count"] = wide[[c.replace("_total", "_count") for c in credit_total]].sum(axis=1)
wide["all_D_count"] = wide[[c.replace("_total", "_count") for c in debit_total]].sum(axis=1)
wide["net_flow"] = wide["all_C_total"] - wide["all_D_total"]
wide["n_channels_used"] = (wide[count_cols] > 0).sum(axis=1)  # channel x direction combos with activity

wide = wide.reset_index()
print(wide.shape)

# %%
"""Join profile + transactions ---------------------------------------- """
def join(profile, name):
    out = profile.merge(wide, on="client_id", how="left", validate="one_to_one", indicator=True)
    assert len(out) == len(profile), f"{name}: row count changed"
    assert (out["_merge"] == "both").all(), f"{name}: clients without transactions"
    out = out.drop(columns="_merge")
    # Drop channel columns nobody in this table uses (e.g. payroll deposits for businesses)
    unused = [c for c in count_cols if out[c].sum() == 0]
    drop = [c.replace("_count", s) for c in unused for s in ["_total", "_count", "_max", "_min"]]
    out = out.drop(columns=drop)
    print(f"{name}: {out.shape} | dropped unused channels: {[c[:-len('_count')] for c in unused]}")
    return out

indiv_clients = join(indiv, "indiv")
biz_clients = join(biz, "biz")

# %%
"""Sanity checks ------------------------------------------------------- """
for name, df in [("indiv", indiv_clients), ("biz", biz_clients)]:
    assert df["client_id"].is_unique, f"{name}: duplicate clients"
    tc = [c for c in df.columns if c.endswith("_total") and not c.startswith("all_")]
    assert (df[tc] >= 0).all().all(), f"{name}: negative totals"
    # per-channel totals add up to the combined columns
    assert (df[[c for c in tc if "_C_" in c]].sum(axis=1) == df["all_C_total"]).all(), f"{name}: credit totals don't add up"
    assert (df[[c for c in tc if "_D_" in c]].sum(axis=1) == df["all_D_total"]).all(), f"{name}: debit totals don't add up"
assert set(indiv_clients["client_id"]).isdisjoint(biz_clients["client_id"])
assert len(indiv_clients) + len(biz_clients) == txn["client_id"].nunique()
print("All join checks passed")

# %%
indiv_clients.to_pickle(DATA / "indiv_clients.pkl")
biz_clients.to_pickle(DATA / "biz_clients.pkl")
# %%
