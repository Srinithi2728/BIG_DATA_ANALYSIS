import time
from datetime import timedelta
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark

WINDOW_MINUTES = 20
spark = get_spark("bd33-stream")

schema = ("tx_id LONG, ts TIMESTAMP, src STRING, dst STRING, amount DOUBLE, "
          "ring_id INT, ring_type STRING, is_fraud INT")

stream = (spark.readStream
          .schema(schema)
          .option("header", True)
          .option("maxFilesPerTrigger", 1)
          .csv("data/stream_in"))

window = None
log = []

def process(batch, batch_id):
    global window
    start = time.time()
    newest, new_rows = batch.agg(F.max("ts"), F.count("*")).first()
    if new_rows == 0:
        return
    combined = batch if window is None else window.unionByName(batch)
    cutoff = newest - timedelta(minutes=WINDOW_MINUTES)
    window = combined.filter(F.col("ts") > F.lit(cutoff)).localCheckpoint()
    size = window.count()
    secs = time.time() - start
    log.append((batch_id, new_rows, size, secs))
    print(f"batch {batch_id:3d} | new {new_rows:4d} | window {size:5d} | {secs:.2f}s")

query = stream.writeStream.foreachBatch(process).trigger(availableNow=True).start()
query.awaitTermination()

result = pd.DataFrame(log, columns=["batch_id", "new_rows", "window_rows", "seconds"])
result.to_csv("results/step3_latency.csv", index=False)
print("Batches:", len(result), "| Total rows:", result["new_rows"].sum())
print("Average seconds per batch:", round(result["seconds"].mean(), 3))
spark.stop()
