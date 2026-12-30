import json, time
from datetime import timedelta
import pandas as pd
from pymongo import MongoClient
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from graphframes import GraphFrame
from session import get_spark
from features import account_features
from dense import dense_scores

spark = get_spark("bd33-alerts")
model = PipelineModel.load("models/graph_neighbour")
threshold = json.load(open("models/thresholds.json"))["graph_neighbour"]
db = MongoClient("mongodb://localhost:27017", serverSelectionTimeoutMS=5000).bd33
db.alerts.drop()

schema = ("tx_id LONG, ts TIMESTAMP, src STRING, dst STRING, amount DOUBLE, "
          "ring_id INT, ring_type STRING, is_fraud INT")
stream = (spark.readStream.schema(schema).option("header", True)
          .option("maxFilesPerTrigger", 1).csv("fresh/data/stream_in"))

window, active, log, count = None, [], [], 0

def neighbour_features(w):
    receivers = (w.groupBy("dst").agg(
        F.countDistinct("src").alias("partners"),
        (F.stddev("amount") / F.mean("amount")).alias("cv"))
        .filter("partners >= 8"))
    return (w.select("src", "dst").distinct().join(receivers, "dst")
            .groupBy(F.col("src").alias("id"))
            .agg(F.min(F.struct("cv", "partners", "dst")).alias("m"))
            .select("id", F.col("m.cv").alias("nb_cv"),
                    F.col("m.partners").alias("nb_partners"),
                    F.col("m.dst").alias("hub"))).toPandas()

def find_rings(w, table):
    flagged = table[table["p"] >= threshold]
    ids = flagged["id"].tolist()
    if not ids:
        return []
    links = (w.filter(F.col("src").isin(ids) & F.col("dst").isin(ids))
             .select("src", "dst").distinct().toPandas())
    hubs = flagged[flagged["nb_cv"] < 0.2][["id", "hub"]]
    hubs.columns = ["src", "dst"]
    links = pd.concat([links, hubs], ignore_index=True).drop_duplicates()
    if links.empty:
        return []
    nodes = pd.DataFrame({"id": pd.unique(links[["src", "dst"]].values.ravel())})
    cc = GraphFrame(spark.createDataFrame(nodes),
                    spark.createDataFrame(links)).connectedComponents().toPandas()
    prob = dict(zip(flagged["id"], flagged["p"]))
    rings = []
    for _, group in cc.groupby("component"):
        members = set(group["id"])
        scores = [prob[m] for m in members if m in prob]
        if len(members) >= 3 and scores:
            rings.append((members, sum(scores) / len(scores)))
    return rings

def save_rings(rings, now):
    global active, count
    active = [a for a in active if a["last_seen"] >= now - timedelta(minutes=20)]
    for members, score in rings:
        match = next((a for a in active if len(set(a["members"]) & members)
                      >= 0.5 * min(len(a["members"]), len(members))), None)
        if match is None:
            count += 1
            match = {"alert_id": count, "first_seen": now, "members": [], "score": 0.0}
            active.append(match)
        match["members"] = sorted(set(match["members"]) | members)
        match["size"] = len(match["members"])
        match["score"] = float(max(match["score"], score))
        match["last_seen"] = now
        db.alerts.replace_one({"alert_id": match["alert_id"]},
                              {k: v for k, v in match.items() if k != "_id"}, upsert=True)

def process(batch, batch_id):
    global window
    marks = [time.perf_counter()]
    mark = lambda: marks.append(time.perf_counter())
    newest = batch.agg(F.max("ts")).first()[0]
    if newest is None:
        return
    combined = batch if window is None else window.unionByName(batch)
    window = combined.filter(
        F.col("ts") > F.lit(newest - timedelta(minutes=20))).localCheckpoint()

    table = account_features(window, newest).toPandas(); mark()
    table["dense_score"] = table["id"].map(dense_scores(window)).fillna(0); mark()
    table = table.merge(neighbour_features(window), on="id", how="left")
    table = table.fillna({"nb_cv": 10, "nb_partners": 0}); mark()
    scored = (model.transform(spark.createDataFrame(table.drop(columns="hub")))
              .select("id", vector_to_array("probability")[1].alias("p")).toPandas())
    table = table.merge(scored, on="id"); mark()
    save_rings(find_rings(window, table), newest); mark()

    steps = [b - a for a, b in zip(marks, marks[1:])]
    log.append([batch_id] + steps + [marks[-1] - marks[0]])
    print(f"batch {batch_id:3d} | alerts so far {count:4d} | {log[-1][-1]:.2f}s", flush=True)

stream.writeStream.foreachBatch(process).trigger(availableNow=True).start().awaitTermination()

cols = ["batch_id", "features", "dense", "neighbour", "model", "rings_mongo", "total"]
lat = pd.DataFrame(log, columns=cols)
lat.to_csv("results/step8_latency.csv", index=False)
json.dump(list(db.alerts.find({}, {"_id": 0})), open("results/alerts.json", "w"),
          default=str, indent=2)
print(lat.drop(columns="batch_id").describe(percentiles=[0.5, 0.95]).round(2).to_string())
spark.stop()
