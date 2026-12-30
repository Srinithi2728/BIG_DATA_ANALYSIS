import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # same data on every run
USERS = np.array([f"U{i:05d}" for i in range(3000)])
MERCHANTS = np.array([f"M{i:04d}" for i in range(200)])
DAY = 24 * 3600
rows = []

def add(sec, src, dst, amount, ring_id=-1, kind="normal"):
    rows.append((sec, str(src), str(dst), round(float(amount), 2), ring_id, kind))

def money():
    return rng.lognormal(6, 1)           # typically a few hundred rupees

def pick(n):
    return rng.choice(USERS, size=n, replace=False)

def start_time():
    return rng.uniform(0, DAY - 600)

# 1. Everyday payments
popularity = 1 / np.arange(1, 201)
popularity /= popularity.sum()
for _ in range(60000):
    src, other = pick(2)
    dst = rng.choice(MERCHANTS, p=popularity) if rng.random() < 0.7 else other
    add(rng.uniform(0, DAY), src, dst, money())

# 2. Honest patterns that look suspicious
for _ in range(30):                      # flash sale
    t, shop = start_time(), rng.choice(MERCHANTS)
    for u in pick(rng.integers(15, 41)):
        add(t + rng.uniform(0, 600), u, shop, money(), kind="flash_sale")

for _ in range(60):                      # friends splitting bills
    t, group = start_time(), pick(rng.integers(3, 6))
    for _ in range(rng.integers(4, 11)):
        a, b = rng.choice(group, size=2, replace=False)
        add(t + rng.uniform(0, 600), a, b, money(), kind="friends")

# 3. Fraud rings
ring = 0
for _ in range(30):                      # cycle
    t, m = start_time(), pick(rng.integers(3, 7))
    base = rng.uniform(2000, 20000)
    for _ in range(rng.integers(1, 4)):
        for i in range(len(m)):
            add(t, m[i], m[(i + 1) % len(m)], base * rng.uniform(0.95, 1.0), ring, "cycle")
            t += rng.uniform(5, 30)
    ring += 1

for _ in range(30):                      # fan-in
    t, m = start_time(), pick(rng.integers(11, 27))
    base = rng.uniform(100, 1000)
    for u in m[1:]:
        add(t + rng.uniform(0, 600), u, m[0], base * rng.uniform(0.9, 1.1), ring, "fan_in")
    ring += 1

for _ in range(30):                      # dense group
    t, m = start_time(), pick(rng.integers(5, 11))
    for _ in range(rng.integers(3 * len(m), 5 * len(m))):
        a, b = rng.choice(m, size=2, replace=False)
        add(t + rng.uniform(0, 600), a, b, 2 * money(), ring, "dense")
    ring += 1

df = pd.DataFrame(rows, columns=["sec", "src", "dst", "amount", "ring_id", "ring_type"])
df = df.sort_values("sec").reset_index(drop=True)
df["ts"] = (pd.Timestamp("2026-01-01") + pd.to_timedelta(df["sec"], unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S")
df["tx_id"] = df.index
df["is_fraud"] = (df["ring_id"] >= 0).astype(int)
df = df[["tx_id", "ts", "src", "dst", "amount", "ring_id", "ring_type", "is_fraud"]]
df.to_csv("data/synthetic_upi.csv", index=False)

print(df.head())
print("Transactions:", len(df), "| Fraud:", df["is_fraud"].sum())
print(df.groupby("ring_type").size())
print("Fraud rings:", df.loc[df["is_fraud"] == 1, "ring_id"].nunique())
