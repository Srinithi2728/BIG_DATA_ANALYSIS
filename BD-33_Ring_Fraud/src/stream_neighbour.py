from datetime import timedelta
import pandas as pd
from pyspark.sql import functions as F
from session import get_spark

spark = get_spark("bd33-neighbour")
schema = ("tx_id LONG, ts TIMESTAMP, src STRING, dst STRING, amount DOUBLE, "
          "ring_id INT, ring_type STRING, is_fraud INT")
stream = (spark.readStream.schema(schema).option("header", True)
          .option("maxFilesPerTrigger", 1).csv("data/stream_in"))

window = None
tables = []

def process(batch, batch_id):
    global window
    newest = batch.agg(F.max("ts")).first()[0]
    if newest is None:
        return
    combined = batch if window is None else window.unionByName(batch)
    window = combined.filter(
        F.col("ts") > F.lit(newest - timedelta(minutes=20))).localCheckpoint()

    receivers = (window.groupBy("dst").agg(
        F.countDistinct("src").alias("partners"),
        (F.stddev("amount") / F.mean("amount")).alias("cv"))
        .filter("partners >= 8"))
    table = (window.select("src", "dst").distinct().join(receivers, "dst")
             .groupBy(F.col("src").alias("id"))
             .agg(F.min(F.struct("cv", "partners")).alias("m"))
             .select("id", F.col("m.cv").alias("nb_cv"),
                     F.col("m.partners").alias("nb_partners"))).toPandas()
    table["batch_id"] = batch_id
    tables.append(table)
    if batch_id % 25 == 0:
        print("done batch", batch_id, flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()

full = pd.read_csv("data/features_full.csv")
full = full.drop(columns=["nb_cv", "nb_partners"], errors="ignore")
full = full.merge(pd.concat(tables), on=["batch_id", "id"], how="left")
full = full.fillna({"nb_cv": 10, "nb_partners": 0})
full.to_csv("data/features_full.csv", index=False)
print("Saved rows:", len(full))
spark.stop()
