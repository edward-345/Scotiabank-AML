"""Multivariate analysis on the client-level tables built by datamerge.py"""
# %%
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "task2-data"

indiv_clients = pd.read_pickle(DATA / "indiv_clients.pkl")
biz_clients = pd.read_pickle(DATA / "biz_clients.pkl")
print(indiv_clients.shape, biz_clients.shape)  # (5000, 87) (5000, 86)

# %%
"""Correlation heatmap: variable set ---------------------------------- """
MIN_ACTIVE = 200  # a channel needs at least this many active clients (~4%) to be included

def channel_group(col):
    """'wire_international_C_total' -> 'wire_C'; 'eft_payroll_C_total' -> 'eft_C'; 'other_payments_D_total' -> 'other_payments_D'"""
    ch, direction, _ = col.rsplit("_", 2)
    group = "other_payments" if ch.startswith("other_payments") else ch.split("_")[0]
    return f"{group}_{direction}"

def heatmap_vars(df, profile_cols):
    """Profile columns + grouped channel totals/counts (sparse channels dropped) + combined columns"""
    totals = [c for c in df.columns if c.endswith("_total") and not c.startswith("all_")]
    out = df[profile_cols].copy()
    dropped = {}
    for g in sorted({channel_group(c) for c in totals}):
        t_cols = [c for c in totals if channel_group(c) == g]
        total = df[t_cols].sum(axis=1)
        count = df[[c.replace("_total", "_count") for c in t_cols]].sum(axis=1)
        active = int((count > 0).sum())
        if active < MIN_ACTIVE:
            dropped[g] = active
            continue
        out[f"{g}_total"] = total
        out[f"{g}_count"] = count
    for c in ["all_C_total", "all_D_total", "all_C_count", "all_D_count", "net_flow", "n_channels_used"]:
        out[c] = df[c]
    print(f"{len(out.columns)} variables | dropped (active clients < {MIN_ACTIVE}): {dropped}")
    return out

indiv_vars = heatmap_vars(indiv_clients, ["age", "annual_income_cad", "account_age"])
biz_vars = heatmap_vars(biz_clients, ["biz_age", "account_age", "employee_count", "annual_sales_cad"])

# %%
"""Correlation heatmap: plot ------------------------------------------ """
# Spearman (rank) correlation: robust to the heavy skew in dollar amounts and to the many zeros
DIVERGING = mpl.colors.LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#d9480f"])  # blue - neutral grey - red

def corr_heatmap(vars_df, title, label_min=0.3):
    corr = vars_df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))  # show the lower triangle only (the matrix is symmetric)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.42 * n + 3, 0.42 * n + 2))
    im = ax.imshow(np.ma.masked_array(corr, mask), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.columns, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # label only the notable correlations, so the numbers don't drown the colours
    for i in range(n):
        for j in range(i):
            r = corr.iat[i, j]
            if abs(r) >= label_min:
                ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(r) >= 0.7 else "#222222")
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman correlation")
    ax.set_title(f"{title}\n(values shown where |r| ≥ {label_min})", loc="left")
    plt.tight_layout()
    plt.show()
    return corr

indiv_corr = corr_heatmap(indiv_vars, "Individuals: profile vs transaction behaviour")
# %%
biz_corr = corr_heatmap(biz_vars, "Businesses: profile vs transaction behaviour")
# %%
"""1) Channel mix: shares of money in / out by channel ---------------- """
# Shares remove the size effect ("bigger clients do more of everything") seen in the heatmaps above.
# Note: shares of one direction add up to 1, which by itself pushes their correlations slightly negative.
def channel_shares(df):
    totals = [c for c in df.columns if c.endswith("_total") and not c.startswith("all_")]
    shares = pd.DataFrame(index=df.index)
    for direction in ["C", "D"]:
        dir_total = df[f"all_{direction}_total"].where(lambda s: s > 0)  # no money that way -> share undefined (NaN)
        for g in sorted({channel_group(c) for c in totals if channel_group(c).endswith(f"_{direction}")}):
            cols = [c for c in totals if channel_group(c) == g]
            shares[f"{g}_share"] = df[cols].sum(axis=1) / dir_total
    return shares

indiv_shares = channel_shares(indiv_clients)
biz_shares = channel_shares(biz_clients)

indiv_share_corr = corr_heatmap(
    pd.concat([indiv_clients[["age", "annual_income_cad", "account_age"]], indiv_shares], axis=1),
    "Individuals: profile vs channel mix (share of money in / out)")
# %%
biz_share_corr = corr_heatmap(
    pd.concat([biz_clients[["biz_age", "account_age", "employee_count", "annual_sales_cad"]], biz_shares], axis=1),
    "Businesses: profile vs channel mix (share of money in / out)")

# %%
"""2) Peer groups: activity and channel mix by sector / occupation ------ """
def peer_table(df, shares, group_col):
    """Per group: size, median money in, % of clients using cash at all, and median share of money in by channel"""
    d = pd.concat([df[[group_col, "all_C_total"]], shares], axis=1)
    d[group_col] = d[group_col].fillna("Missing")
    t = d.groupby(group_col).agg(
        n=("all_C_total", "size"),
        median_money_in=("all_C_total", "median"),
        pct_using_cash_in=("cash_C_share", lambda s: (s > 0).mean() * 100),
    )
    in_shares = [c for c in shares.columns if c.endswith("_C_share")]
    med = d.groupby(group_col)[in_shares].median() * 100
    med.columns = [f"median_%_{c.replace('_C_share', '')}_in" for c in in_shares]
    return t.join(med).sort_values("median_money_in", ascending=False).round(1)

biz_peers = peer_table(biz_clients, biz_shares, "naics_sector")
biz_peers
# %%
indiv_peers = peer_table(indiv_clients, indiv_shares, "noc_broad_category")
indiv_peers

# %%
def share_boxplot(df, shares, group_col, share_col, title):
    """Box plot of one channel share by group, among clients who have money coming in"""
    d = pd.concat([df[group_col].fillna("Missing"), shares[share_col]], axis=1).dropna()
    order = d.groupby(group_col)[share_col].median().sort_values().index
    _, ax = plt.subplots(figsize=(9, 0.38 * len(order) + 1.5))
    ax.boxplot([d.loc[d[group_col] == g, share_col] * 100 for g in order], vert=False, widths=0.6,
               flierprops=dict(marker=".", markersize=3, alpha=0.4))
    ax.set_yticks(range(1, len(order) + 1), [textwrap.fill(g, 45) for g in order], fontsize=8)
    ax.set_xlabel("% of money in")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

share_boxplot(biz_clients, biz_shares, "naics_sector", "cash_C_share", "Businesses: cash share of money in, by NAICS sector")
# %%
share_boxplot(indiv_clients, indiv_shares, "noc_broad_category", "cash_C_share", "Individuals: cash share of money in, by NOC broad category")

# %%
"""3) Profile vs activity on log scales: expected relationship and mismatch ---- """
def profile_fit(df, x_col, y_col, title, xlabel, top_pct=1, min_x=0):
    """Fit log10(y) ~ log10(x); residual = how far a client's activity is from what their profile predicts.
    Values of x below min_x are treated as implausible (e.g. $1 incomes) and left out of the fit."""
    d = df[[x_col, y_col]].dropna()
    d = d[(d[x_col] > 0) & (d[y_col] > 0)]  # logs need positive values
    implausible = d[d[x_col] < min_x]
    if len(implausible):
        print(f"Left out of the fit: {len(implausible)} clients with {x_col} < {min_x:,}:",
              implausible[x_col].value_counts().to_dict())
    d = d[d[x_col] >= min_x]
    lx, ly = np.log10(d[x_col]), np.log10(d[y_col])
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (intercept + slope * lx)  # in log10 units: +1 = 10x more activity than expected
    flag = resid.abs() >= resid.abs().quantile(1 - top_pct / 100)
    r = np.corrcoef(lx, ly)[0, 1]

    _, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(d.loc[~flag, x_col], d.loc[~flag, y_col], s=6, alpha=0.25, color="#257de0", label="clients")
    ax.scatter(d.loc[flag, x_col], d.loc[flag, y_col], s=16, alpha=0.9, color="#d9480f",
               label=f"largest {top_pct}% mismatches")
    xs = np.logspace(lx.min(), lx.max(), 50)
    ax.plot(xs, 10 ** (intercept + slope * np.log10(xs)), color="#222222", linewidth=1.5,
            label=f"fit: slope {slope:.2f}, r = {r:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Total money in (all channels, CAD)")
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("${x:,.0f}"))
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("${x:,.0f}"))
    note = f"; {len(implausible)} below ${min_x:,} left out" if len(implausible) else ""
    ax.set_title(f"{title}\n({len(d)} clients; {len(df) - len(d) - len(implausible)} with missing or zero values{note})", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()
    return resid.rename(f"resid_{y_col}_vs_{x_col}")

# 7 individuals report an income of exactly $1 (placeholder or error?); keep them out of the fit
indiv_resid = profile_fit(indiv_clients, "annual_income_cad", "all_C_total",
                          "Individuals: income vs money in", "Annual income (CAD)", min_x=1000)
# %%
biz_resid = profile_fit(biz_clients, "annual_sales_cad", "all_C_total",
                        "Businesses: annual sales vs money in", "Annual sales (CAD)")
# %%
# Clients whose money in is furthest from what their income / sales predicts (log10 units: +1 = 10x expected)
indiv_clients.join(indiv_resid).dropna(subset=[indiv_resid.name]).sort_values(indiv_resid.name, key=abs, ascending=False)[
    ["client_id", "annual_income_cad", "all_C_total", "noc_broad_category", indiv_resid.name]].head(15)
# %%
biz_clients.join(biz_resid).dropna(subset=[biz_resid.name]).sort_values(biz_resid.name, key=abs, ascending=False)[
    ["client_id", "annual_sales_cad", "all_C_total", "naics_sector", biz_resid.name]].head(15)
# %%
