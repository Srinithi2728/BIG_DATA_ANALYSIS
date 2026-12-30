import time
from datetime import timedelta
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark
from dense import dense_scores

spark = get_spark("bd33-dense")
schema = ("tx_id LONG, ts TIMESTAMP, src STRING, dst STRING, amount DOUBLE, "
          "ring_id INT, ring_type STRING, is_fraud INT")
stream = (spark.readStream.schema(schema).option("header", True)
          .option("maxFilesPerTrigger", 1).csv("data/stream_in"))

window = None
rows, log = [], []

def process(batch, batch_id):
    global window
    start = time.perf_counter()
    newest = batch.agg(F.max("ts")).first()[0]
    if newest is None:
        return
    combined = batch if window is None else window.unionByName(batch)
    window = combined.filter(
        F.col("ts") > F.lit(newest - timedelta(minutes=20))).localCheckpoint()
    scores = dense_scores(window)
    secs = time.perf_counter() - start
    rows.extend((batch_id, k, v) for k, v in scores.items())
    log.append((batch_id, secs))
    print(f"batch {batch_id:3d} | accounts {len(scores):5d} | {secs:.2f}s", flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()

dense = pd.DataFrame(rows, columns=["batch_id", "id", "dense_score"])
full = pd.read_csv("data/features.csv").merge(dense, on=["batch_id", "id"], how="left")
full["dense_score"] = full["dense_score"].fillna(0)
full.to_csv("data/features_full.csv", index=False)
pd.DataFrame(log, columns=["batch_id", "seconds"]).to_csv(
    "results/step5_latency.csv", index=False)

print("Rows:", len(full))
print(full.groupby("ring_type")["dense_score"].describe().round(2).to_string())
print("Average seconds per window:", round(sum(s for _, s in log) / len(log), 2))
spark.stop()
