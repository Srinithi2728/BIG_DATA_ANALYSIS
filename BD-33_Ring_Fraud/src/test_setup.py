from graphframes import GraphFrame
from session import get_spark

spark = get_spark("setup-test")

v = spark.createDataFrame([("A",), ("B",), ("C",), ("D",)], ["id"])
e = spark.createDataFrame(
    [("A", "B", 500.0), ("B", "C", 490.0),
     ("C", "A", 480.0), ("D", "A", 20.0)],
    ["src", "dst", "amount"])
g = GraphFrame(v, e)

print("In-degrees")
g.inDegrees.show()

print("3-cycles")
g.find("(a)-[]->(b); (b)-[]->(c); (c)-[]->(a)") \
 .select("a.id", "b.id", "c.id").show()

print("Connected components")
g.connectedComponents().show()

spark.stop()
