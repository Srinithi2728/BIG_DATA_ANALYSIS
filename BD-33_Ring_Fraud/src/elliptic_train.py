import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array
from session import get_spark

base = "data/elliptic"
feat = pd.read_csv(f"{base}/elliptic_txs_features.csv", header=None)
feat.columns = ["id", "step"] + [f"f{i}" for i in range(2, 167)]
cls = pd.read_csv(f"{base}/elliptic_txs_classes.csv", dtype={"class": str})
cls.columns = ["id", "class"]
graph = pd.read_csv(f"{base}/graph_features.csv")
data = feat.merge(cls[cls["class"] != "unknown"], on="id").merge(graph, on="id", how="left")
data = data.fillna(0)
data["label"] = (data["class"] == "1").astype(int)
data.drop(columns="class").to_csv(f"{base}/labelled.csv", index=False)

spark = get_spark("bd33-elliptic-train")
df = spark.read.csv(f"{base}/labelled.csv", header=True, inferSchema=True)
train = df.filter("step < 30")
valid = df.filter("step >= 30 AND step < 35")
test = df.filter("step >= 35")
pos = train.filter("label = 1").count()
w = (train.count() - pos) / pos
train = train.withColumn("weight", F.when(F.col("label") == 1, w).otherwise(1.0)).cache()

ours = ["out_deg", "in_deg", "next_in_max", "prev_out_max", "dense_score"]
local = [f"f{i}" for i in range(2, 95)]
every = [f"f{i}" for i in range(2, 167)]
sets = {"graph_only": ours, "local": local, "local+graph": local + ours,
        "all_165": every, "all_165+graph": every + ours}

def predict(model, d):
    return model.transform(d).select(
        "label", vector_to_array("probability")[1].alias("p")).toPandas()

def scores(d, t):
    flag, real = d["p"] >= t, d["label"] == 1
    tp = (flag & real).sum()
    pr, rc = tp / max(flag.sum(), 1), tp / max(real.sum(), 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)

rows = []
for name, cols in sets.items():
    print("Training", name, flush=True)
    model = Pipeline(stages=[
        VectorAssembler(inputCols=cols, outputCol="features"),
        RandomForestClassifier(labelCol="label", weightCol="weight",
                               numTrees=50, maxDepth=10, seed=42)]).fit(train)
    v = predict(model, valid)
    t = max(np.arange(0.05, 0.96, 0.01), key=lambda x: scores(v, x)[2])
    d = predict(model, test)
    pr, rc, f1 = scores(d, t)
    rows.append({"model": name, "precision": pr, "recall": rc, "f1": f1,
                 "p@100": d.sort_values("p", ascending=False).head(100)["label"].mean()})

result = pd.DataFrame(rows)
result.to_csv("results/elliptic_summary.csv", index=False)
print(result.round(3).to_string(index=False))
spark.stop()
