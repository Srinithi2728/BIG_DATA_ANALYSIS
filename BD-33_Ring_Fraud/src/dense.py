from pyspark.sql import functions as F

def dense_scores(window, eps=0.1):
    pairs = window.filter("src != dst").groupBy("src", "dst").count()
    senders = pairs.groupBy("dst").agg(F.count("*").alias("k"))
    edges = (pairs.join(senders, "dst")
             .select("src", "dst", (F.col("count") / F.log(F.col("k") + 5)).alias("w"))
             .coalesce(4).localCheckpoint())
    score = {}
    while True:
        rows = (edges.select(F.col("src").alias("id"), "w")
                .unionByName(edges.select(F.col("dst").alias("id"), "w"))
                .groupBy("id").agg(F.sum("w").alias("d")).collect())
        if not rows:
            break
        density = sum(r["d"] for r in rows) / 2 / len(rows)
        for r in rows:
            score[r["id"]] = max(score.get(r["id"], 0.0), density)
        keep = [r["id"] for r in rows if r["d"] > 2 * (1 + eps) * density]
        if not keep:
            break
        edges = (edges.filter(F.col("src").isin(keep) & F.col("dst").isin(keep))
                 .localCheckpoint())
    return score
