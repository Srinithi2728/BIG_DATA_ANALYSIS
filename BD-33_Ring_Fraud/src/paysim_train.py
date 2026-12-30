import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array
from session import get_spark

spark = get_spark("bd33-paysim-train")
df = spark.read.option("recursiveFileLookup", "true").parquet("data/paysim/features")
train = df.filter("day < 18").sampleBy("label", {0: 0.05, 1: 1.0}, seed=42).cache()
valid = df.filter("day >= 18 AND day < 23")
test = df.filter("day >= 23")

basic = ["amount", "is_cashout"]
graph = ["out_deg", "in_deg", "in_partners", "in_amt", "in_cv",
         "dst_out", "src_dense", "dst_dense"]
rows = []

def predict(model, d):
    return model.transform(d).select(
        "label", vector_to_array("probability")[1].alias("p")).toPandas()

def scores(d, t):
    flag, real = d["p"] >= t, d["label"] == 1
    tp = (flag & real).sum()
    pr, rc = tp / max(flag.sum(), 1), tp / max(real.sum(), 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)

for name, cols in {"transaction_only": basic, "with_graph": basic + graph}.items():
    print("Training", name, flush=True)
    model = Pipeline(stages=[
        VectorAssembler(inputCols=cols, outputCol="features"),
        RandomForestClassifier(labelCol="label", numTrees=50, maxDepth=10, seed=42)
    ]).fit(train)
    v = predict(model, valid)
    t = max(np.arange(0.05, 0.96, 0.01), key=lambda x: scores(v, x)[2])
    d = predict(model, test)
    pr, rc, f1 = scores(d, t)
    rows.append({"model": name, "precision": pr, "recall": rc, "f1": f1,
                 "p@100": d.sort_values("p", ascending=False).head(100)["label"].mean()})

result = pd.DataFrame(rows)
result.to_csv("results/paysim_summary.csv", index=False)
print(result.round(3).to_string(index=False))
spark.stop()
