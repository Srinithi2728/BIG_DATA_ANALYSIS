import os, shutil, time
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark
from dense import dense_scores

base = "data/elliptic"
steps = pd.read_csv(f"{base}/elliptic_txs_features.csv", header=None, usecols=[0, 1],
                    names=["src", "step"])
edges = pd.read_csv(f"{base}/elliptic_txs_edgelist.csv")
edges.columns = ["src", "dst"]
edges = edges.merge(steps, on="src")

out_dir = f"{base}/stream_in"
shutil.rmtree(out_dir, ignore_errors=True)
os.makedirs(out_dir)
now = time.time() - 3600
for step, part in edges.groupby("step"):
    path = f"{out_dir}/step_{step:02d}.csv"
    part[["src", "dst"]].to_csv(path, index=False)
    os.utime(path, (now + step, now + step))

spark = get_spark("bd33-elliptic")
stream = (spark.readStream.schema("src LONG, dst LONG").option("header", True)
          .option("maxFilesPerTrigger", 1).csv(out_dir))
tables, log = [], []

def process(batch, batch_id):
    start = time.perf_counter()
    e = batch.localCheckpoint()
    out = e.groupBy("src").agg(F.count("*").alias("out_deg"))
    inc = e.groupBy("dst").agg(F.count("*").alias("in_deg"))
    down = e.join(inc, "dst").groupBy("src").agg(F.max("in_deg").alias("next_in_max"))
    up = e.join(out, "src").groupBy("dst").agg(F.max("out_deg").alias("prev_out_max"))
    table = (e.select(F.col("src").alias("id"))
             .union(e.select(F.col("dst").alias("id"))).distinct())
    for part, key in ((out, "src"), (inc, "dst"), (down, "src"), (up, "dst")):
        table = table.join(part.withColumnRenamed(key, "id"), "id", "left")
    table = table.fillna(0).toPandas()
    table["dense_score"] = table["id"].map(dense_scores(e)).fillna(0)
    tables.append(table)
    log.append((batch_id, time.perf_counter() - start))
    print(f"step {batch_id + 1:2d} | nodes {len(table):5d} | {log[-1][1]:.2f}s", flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()
pd.concat(tables).to_csv(f"{base}/graph_features.csv", index=False)
lat = pd.DataFrame(log, columns=["batch_id", "seconds"])
lat.to_csv("results/elliptic_latency.csv", index=False)
print("Average seconds per step:", round(lat["seconds"].mean(), 2))
spark.stop()
