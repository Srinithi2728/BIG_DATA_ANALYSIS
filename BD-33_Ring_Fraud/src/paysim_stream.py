import glob, os, shutil, time
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark

base = "data/paysim"
parts = []
for c in pd.read_csv(glob.glob(f"{base}/PS_*.csv")[0], chunksize=500000,
                     usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]):
    parts.append(c[c["type"].isin(["TRANSFER", "CASH_OUT"])])
tx = pd.concat(parts).rename(columns={"nameOrig": "src", "nameDest": "dst", "isFraud": "label"})
tx["day"] = (tx["step"] - 1) // 24
tx["is_cashout"] = (tx["type"] == "CASH_OUT").astype(int)

shutil.rmtree(f"{base}/stream_in", ignore_errors=True)
shutil.rmtree(f"{base}/features", ignore_errors=True)
os.makedirs(f"{base}/stream_in")
now = time.time() - 3600
for day, g in tx.groupby("day"):
    path = f"{base}/stream_in/day_{day:02d}.csv"
    g[["day", "is_cashout", "amount", "src", "dst", "label"]].to_csv(path, index=False)
    os.utime(path, (now + day, now + day))
del tx, parts

spark = get_spark("bd33-paysim")

def dense(e):
    k = e.groupBy("dst").agg(F.countDistinct("src").alias("k"))
    edges = (e.groupBy("src", "dst").count().join(k, "dst")
             .select("src", "dst", (F.col("count") / F.log(F.col("k") + 5)).alias("w"))
             .localCheckpoint())
    score = {}
    for _ in range(30):
        d = (edges.select(F.col("src").alias("id"), "w")
             .unionByName(edges.select(F.col("dst").alias("id"), "w"))
             .groupBy("id").agg(F.sum("w").alias("d")).toPandas())
        if d.empty:
            break
        density = d["d"].sum() / 2 / len(d)
        for i in d["id"]:
            score[i] = max(score.get(i, 0.0), density)
        keep = d[d["d"] > 2.2 * density][["id"]]
        if keep.empty:
            break
        ids = F.broadcast(spark.createDataFrame(keep))
        edges = (edges.join(ids.withColumnRenamed("id", "src"), "src", "left_semi")
                 .join(ids.withColumnRenamed("id", "dst"), "dst", "left_semi")
                 .localCheckpoint())
    return spark.createDataFrame(pd.DataFrame(list(score.items()), columns=["id", "dense"]))

schema = "day INT, is_cashout INT, amount DOUBLE, src STRING, dst STRING, label INT"
stream = (spark.readStream.schema(schema).option("header", True)
          .option("maxFilesPerTrigger", 1).csv(f"{base}/stream_in"))
log = []

def process(batch, batch_id):
    start = time.perf_counter()
    e = batch.localCheckpoint()
    out = e.groupBy("src").agg(F.count("*").alias("out_deg"))
    inc = e.groupBy("dst").agg(
        F.count("*").alias("in_deg"), F.countDistinct("src").alias("in_partners"),
        F.sum("amount").alias("in_amt"),
        (F.stddev("amount") / F.mean("amount")).alias("in_cv"))
    s = dense(e)
    table = (e.join(out, "src").join(inc, "dst")
             .join(out.select(F.col("src").alias("dst"), F.col("out_deg").alias("dst_out")),
                   "dst", "left")
             .join(s.toDF("src", "src_dense"), "src", "left")
             .join(s.toDF("dst", "dst_dense"), "dst", "left")
             .fillna(-1, ["in_cv"]).fillna(0))
    table.write.mode("overwrite").parquet(f"{base}/features/batch_{batch_id:02d}")
    log.append((batch_id, time.perf_counter() - start))
    print(f"day {batch_id + 1:2d} | {log[-1][1]:.1f}s", flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()
lat = pd.DataFrame(log, columns=["batch_id", "seconds"])
lat.to_csv("results/paysim_latency.csv", index=False)
print("Average seconds per day-window:", round(lat["seconds"].mean(), 1))
spark.stop()
