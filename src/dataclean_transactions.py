"""Data processing and cleaning for transaction_summary.csv"""
# %%
from pathlib import Path
import json
import re
import pandas as pd

DATA = Path(__file__).parent.parent / "task2-data"

data = pd.read_csv(DATA / 'transaction_summary.csv')
print(data.head())
print(data.shape) # (10000, 2)

print(data.tail())
print(data.shape)

# %%
"""Parse transaction_summary into a long table: one row per (client_id, channel, direction)"""

HEADER_RE = re.compile(r'^(?P<channel>[^()\n]+):$')
STATS_RE = re.compile(
    r'^\((?P<direction>[CD])\) '
    r'Total: (?P<total>[\d,]+), Max: (?P<max>[\d,]+), '
    r'Min: (?P<min>[\d,]+), Count: (?P<count>\d+)'
    r'(?: \| Additional details: (?P<details>.*))?$'
)
# Split details only on " | " followed by a known key, since messages can contain " | "
DETAIL_KEYS = ['Methods', 'Original methods', 'Messages', 'Countries']
DETAIL_SPLIT_RE = re.compile(r' \| (?=(?:' + '|'.join(DETAIL_KEYS) + r'): )')


def to_int(s):
    return int(s.replace(',', ''))


def parse_details(details):
    """'Methods: a, b | Original methods: c' -> {'methods': 'a, b', 'original_methods': 'c'}"""
    out = {}
    if not details:
        return out
    for part in DETAIL_SPLIT_RE.split(details):
        key, _, value = part.partition(': ')
        if key not in DETAIL_KEYS:
            raise ValueError(f'Unknown detail key: {part!r}')
        col = key.lower().replace(' ', '_')
        out[col] = json.loads(value) if key == 'Messages' else value
    return out


def parse_summary(client_id, summary):
    rows = []
    channel = None
    for line in summary.split('\n'):
        if m := HEADER_RE.match(line):
            channel = m['channel']
        elif m := STATS_RE.match(line):
            if channel is None:
                raise ValueError(f'{client_id}: stats line before any channel header')
            rows.append({
                'client_id': client_id,
                'channel': channel,
                'direction': m['direction'],
                'total': to_int(m['total']),
                'max': to_int(m['max']),
                'min': to_int(m['min']),
                'count': int(m['count']),
                **parse_details(m['details']),
            })
        else:
            raise ValueError(f'{client_id}: unrecognised line {line!r}')
    return rows


records = [
    row
    for cid, summary in zip(data['client_id'], data['transaction_summary'])
    for row in parse_summary(cid, summary)
]

DETAIL_COLS = [k.lower().replace(' ', '_') for k in DETAIL_KEYS]
txn = pd.DataFrame(records).reindex(
    columns=['client_id', 'channel', 'direction', 'total', 'max', 'min', 'count'] + DETAIL_COLS
)
# 'eft - payroll' -> 'eft', 'wire - domestic' -> 'wire'; plain channels map to themselves
txn.insert(2, 'channel_group', txn['channel'].str.split(' - ').str[0])

print(txn.head(10))
print(txn.shape)  # (60234, 12)

# %%
"""Sanity checks on the parsed table"""

assert txn.set_index(['client_id', 'channel', 'direction']).index.is_unique
assert set(txn['client_id']) == set(data['client_id'])
assert (txn['min'] <= txn['max']).all()
assert (txn['max'] <= txn['total']).all()
assert (txn['count'] >= 1).all()
single = txn['count'] == 1
assert (txn.loc[single, 'min'] == txn.loc[single, 'total']).all()
assert (txn.loc[single, 'max'] == txn.loc[single, 'total']).all()
print('All sanity checks passed')

print(txn['channel'].value_counts())
print(txn[DETAIL_COLS].notna().sum())
# %%
txn.to_csv(DATA / 'transactions_long.csv', index=False)
txn.to_pickle(DATA / 'transactions_long.pkl')   # keeps messages as real lists
# %%
txn.head(20)
# %%
txn.info()
# %%
txn.describe().apply(lambda s: s.apply('{:,.2f}'.format))
# %%
txn.shape # 60234, 12

"""
12/21/26 : Converted to by-row transaction summary. Leave
alone for now until we figure out analysing summary stats
"""

