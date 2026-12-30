from datetime import timedelta
import pandas as pd
from pymongo import MongoClient

tx = pd.read_csv("fresh/data/synthetic_upi.csv", parse_dates=["ts"])
rings = {}
for rid, g in tx[tx["is_fraud"] == 1].groupby("ring_id"):
    rings[rid] = (set(g["src"]) | set(g["dst"]), g["ts"].min(), g["ts"].max(),
                  g["ring_type"].iloc[0])

alerts = list(MongoClient().bd33.alerts.find().sort("score", -1))
found, correct = set(), []
for a in alerts:
    members, ok = set(a["members"]), False
    for rid, (ring, start, end, _) in rings.items():
        if start <= a["last_seen"] and end >= a["first_seen"] - timedelta(minutes=20):
            common = len(members & ring)
            ok = ok or common >= 0.5 * len(members)
            if common >= 0.5 * len(ring):
                found.add(rid)
    correct.append(ok)

print("Alerts:", len(alerts), "| Alert precision:", round(sum(correct) / max(len(correct), 1), 3))
for k in (10, 20, 50):
    print(f"precision@{k}:", round(sum(correct[:k]) / max(len(correct[:k]), 1), 3))
for kind in ("cycle", "dense", "fan_in"):
    ids = [r for r, v in rings.items() if v[3] == kind]
    print(f"{kind}: {sum(r in found for r in ids)} of {len(ids)} rings found")
