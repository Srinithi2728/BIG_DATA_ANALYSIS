import json
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from session import get_spark

spark = get_spark("bd33-eval")
data = spark.read.csv("data/features_full.csv", header=True, inferSchema=True)
thresholds = json.load(open("../models/thresholds.json"))
summary = []

for name, t in thresholds.items():
    model = PipelineModel.load(f"../models/{name}")
    d = (model.transform(data)
         .withColumn("p", vector_to_array("probability")[1])
         .select("id", "ring_id", "ring_type", "is_fraud", "p").toPandas())
    flag, real = d["p"] >= t, d["is_fraud"] == 1
    tp = (flag & real).sum()
    precision, recall = tp / max(flag.sum(), 1), tp / real.sum()
    top = d.sort_values("p", ascending=False)
    summary.append({"model": name, "precision": precision, "recall": recall,
                    "f1": 2 * precision * recall / max(precision + recall, 1e-9),
                    "p@100": top.head(100)["is_fraud"].mean()})
    if name == "graph_neighbour":
        members = d[real].assign(hit=flag[real].astype(float))
        members = members.groupby(["ring_type", "ring_id", "id"])["hit"].max()
        rings = members.groupby(["ring_type", "ring_id"]).mean()
        ring_table = rings.groupby("ring_type").agg(["count", "mean"])

result = pd.DataFrame(summary)
result.to_csv("results/fresh_summary.csv", index=False)
print("\nFRESH DATA\n", result.round(3).to_string(index=False))
print("\nRINGS: count and share of members found\n", ring_table.round(2).to_string())
spark.stop()
