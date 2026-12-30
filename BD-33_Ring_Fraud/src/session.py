from pyspark.sql import SparkSession

def get_spark(app="bd33"):
    spark = (SparkSession.builder
        .appName(app)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.hadoop.fs.defaultFS", "file:///")   # use local files, not HDFS
        .config("spark.jars.packages",
                "io.graphframes:graphframes-spark3_2.12:0.12.2")
        .getOrCreate())
    spark.sparkContext.setCheckpointDir("file:///tmp/bd33_checkpoints")
    spark.sparkContext.setLogLevel("ERROR")
    return spark
