import json
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array
from session import get_spark
from features import FEATURES

spark = get_spark("bd33-train")
data = spark.read.csv("data/features_full.csv", header=True, inferSchema=True)

# Time split, with gaps so that windows do not overlap
train = data.filter("batch_id < 170")
valid = data.filter("batch_id >= 174 AND batch_id < 228")
test = data.filter("batch_id >= 232")

pos = train.filter("is_fraud = 1").count()
neg = train.count() - pos
train = train.withColumn(
    "weight", F.when(F.col("is_fraud") == 1, neg / pos).otherwise(1.0)).cache()

sets = {
    "transaction_only": ["out_deg", "out_amt", "in_deg", "in_amt", "in_amt_cv"],
    "dense_only": ["dense_score"],
    "all_graph": FEATURES + ["dense_score"],
    "graph_neighbour": FEATURES + ["dense_score", "nb_cv", "nb_partners"],
}

def predict(model, df):
    return (model.transform(df)
            .withColumn("p", vector_to_array("probability")[1])
            .select("batch_id", "id", "ring_id", "ring_type", "is_fraud", "p")
            .toPandas())

def scores(d, t):
    flag, real = d["p"] >= t, d["is_fraud"] == 1
    tp = (flag & real).sum()
    precision = tp / max(flag.sum(), 1)
    recall = tp / max(real.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return precision, recall, f1

summary, thresholds = [], {}
for name, cols in sets.items():
    print("Training", name, flush=True)
    model = Pipeline(stages=[
        VectorAssembler(inputCols=cols, outputCol="features"),
        RandomForestClassifier(labelCol="is_fraud", weightCol="weight",
                               numTrees=50, maxDepth=8, seed=42)
    ]).fit(train)

    v = predict(model, valid)
    best = float(max(np.arange(0.05, 0.96, 0.01), key=lambda t: scores(v, t)[2]))
    d = predict(model, test)
    precision, recall, f1 = scores(d, best)
    top = d.sort_values("p", ascending=False)
    summary.append({"model": name, "threshold": round(best, 2),
                    "precision": precision, "recall": recall, "f1": f1,
                    "p@50": top.head(50)["is_fraud"].mean(),
                    "p@100": top.head(100)["is_fraud"].mean()})
    thresholds[name] = best
    model.write().overwrite().save(f"models/{name}")
    d.to_csv(f"results/pred_{name}.csv", index=False)

    if name == "graph_neighbour":
        fraud = d[d["is_fraud"] == 1].copy()
        fraud["hit"] = fraud["p"] >= best
        members = fraud.groupby(["ring_type", "ring_id", "id"])["hit"].max()
        rings = members.astype(float).groupby(["ring_type", "ring_id"]).mean()
        ring_table = rings.groupby("ring_type").agg(
            rings="count",
            any_member=lambda s: (s > 0).mean(),
            half_members=lambda s: (s >= 0.5).mean(),
            members_found="mean")
        importance = pd.Series(model.stages[-1].featureImportances.toArray(), index=cols)

result = pd.DataFrame(summary)
result.to_csv("results/step6_summary.csv", index=False)
json.dump(thresholds, open("models/thresholds.json", "w"))

print("\nTEST RESULTS\n", result.round(3).to_string(index=False))
print("\nRING-LEVEL (graph_neighbour)\n", ring_table.round(2).to_string())
print("\nFEATURE IMPORTANCE\n", importance.sort_values(ascending=False).round(3).to_string())
spark.stop()
