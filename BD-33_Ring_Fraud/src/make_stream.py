import os, shutil, time
import pandas as pd

df = pd.read_csv("data/synthetic_upi.csv", parse_dates=["ts"])
out = "data/stream_in"
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)

base = time.time() - 3600
for i, (_, part) in enumerate(df.groupby(df["ts"].dt.floor("5min"))):
    path = f"{out}/batch_{i:04d}.csv"
    part.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    os.utime(path, (base + i, base + i))   # makes Spark read files in time order

print("Files created:", i + 1)
