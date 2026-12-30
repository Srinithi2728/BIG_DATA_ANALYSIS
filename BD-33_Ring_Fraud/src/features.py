from datetime import timedelta
from pyspark.sql import functions as F
from graphframes import GraphFrame

FEATURES = ["out_deg", "out_partners", "out_amt", "in_deg", "in_partners",
            "in_amt", "in_amt_cv", "burst", "two_way", "cycle3", "relay"]

def account_features(window, newest):
    out = window.groupBy(F.col("src").alias("id")).agg(
        F.count("*").alias("out_deg"),
        F.countDistinct("dst").alias("out_partners"),
        F.sum("amount").alias("out_amt"))
    inc = window.groupBy(F.col("dst").alias("id")).agg(
        F.count("*").alias("in_deg"),
        F.countDistinct("src").alias("in_partners"),
        F.sum("amount").alias("in_amt"),
        (F.stddev("amount") / F.mean("amount")).alias("in_amt_cv"))

    # Degree burst: last 5 minutes against the 15 minutes before
    both = window.select(F.col("src").alias("id"), "ts").unionByName(
        window.select(F.col("dst").alias("id"), "ts"))
    recent = (F.col("ts") > F.lit(newest - timedelta(minutes=5))).cast("int")
    burst = (both.groupBy("id")
             .agg(F.sum(recent).alias("r"), F.count("*").alias("n"))
             .select("id", (F.col("r") / ((F.col("n") - F.col("r")) / 3 + 1)).alias("burst")))

    # Motifs
    edges = window.select("src", "dst").distinct()
    reverse = edges.select(F.col("dst").alias("src"), F.col("src").alias("dst"))
    two_way = (edges.join(reverse, ["src", "dst"])
               .groupBy(F.col("src").alias("id")).agg(F.count("*").alias("two_way")))

    graph = GraphFrame(burst.select("id"), edges)
    cycle3 = (graph.find("(a)-[]->(b); (b)-[]->(c); (c)-[]->(a)")
              .groupBy(F.col("a.id").alias("id")).agg(F.count("*").alias("cycle3")))

    first = window.select(F.col("dst").alias("id"), F.col("ts").alias("t1"),
                          F.col("amount").alias("a1"))
    second = window.select(F.col("src").alias("id"), F.col("ts").alias("t2"),
                           F.col("amount").alias("a2"))
    gap = F.unix_timestamp("t2") - F.unix_timestamp("t1")
    relay = (first.join(second, "id")
             .filter((gap > 0) & (gap <= 60) &
                     F.col("a2").between(F.col("a1") * 0.9, F.col("a1") * 1.1))
             .groupBy("id").agg(F.count("*").alias("relay")))

    result = burst
    for part in (out, inc, two_way, cycle3, relay):
        result = result.join(part, "id", "left")
    return result.fillna(-1, ["in_amt_cv"]).fillna(0)

def account_labels(window):
    fraud = window.filter("is_fraud = 1")
    ids = fraud.select(F.col("src").alias("id"), "ring_id", "ring_type").unionByName(
        fraud.select(F.col("dst").alias("id"), "ring_id", "ring_type"))
    return ids.groupBy("id").agg(F.max("ring_id").alias("ring_id"),
                                 F.first("ring_type").alias("ring_type"))
