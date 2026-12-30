import time
from datetime import timedelta
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark
from features import FEATURES, account_features, account_labels

spark = get_spark("bd33-features")
schema = ("tx_id LONG, ts TIMESTAMP, src STRING, dst STRING, amount DOUBLE, "
          "ring_id INT, ring_type STRING, is_fraud INT")
stream = (spark.readStream.schema(schema).option("header", True)
          .option("maxFilesPerTrigger", 1).csv("data/stream_in"))

window = None
tables, log = [], []

def process(batch, batch_id):
    global window
    start = time.perf_counter()
    newest = batch.agg(F.max("ts")).first()[0]
    if newest is None:
        return
    combined = batch if window is None else window.unionByName(batch)
    window = combined.filter(
        F.col("ts") > F.lit(newest - timedelta(minutes=20))).localCheckpoint()
    table = account_features(window, newest).toPandas()
    secs = time.perf_counter() - start          # labels are not part of latency

    table = table.merge(account_labels(window).toPandas(), on="id", how="left")
    table["is_fraud"] = table["ring_id"].notna().astype(int)
    table["ring_id"] = table["ring_id"].fillna(-1).astype(int)
    table["ring_type"] = table["ring_type"].fillna("none")
    table.insert(0, "batch_id", batch_id)
    tables.append(table)
    log.append((batch_id, len(table), secs))
    print(f"batch {batch_id:3d} | accounts {len(table):5d} | {secs:.2f}s", flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()

df = pd.concat(tables, ignore_index=True)
df.to_csv("data/features.csv", index=False)
pd.DataFrame(log, columns=["batch_id", "accounts", "seconds"]).to_csv(
    "results/step4_latency.csv", index=False)

print("Rows:", len(df), "| Fraud rows:", df["is_fraud"].sum())
print(df.groupby("ring_type")[FEATURES].mean().T.round(2).to_string())
spark.stop()
