import os
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("FraudReport")
         .master("local[*]")
         .config("spark.driver.memory", "2g")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

path = "data/stream_out/alerts"
if not os.path.exists(path):
    print("no alerts were produced by the streaming job")
else:
    alerts = spark.read.parquet(path)
    total = alerts.count()
    true_fraud = alerts.filter("is_fraud = 1").count()
    print(f"total alerts = {total}, real frauds among them = {true_fraud}, "
          f"alert precision = {true_fraud / total:.3f}")

    by_cat = (alerts.groupBy("category")
              .agg(F.count("*").alias("alerts"),
                   F.round(F.sum("amt"), 2).alias("flagged_amount"))
              .orderBy(F.desc("alerts")))
    by_cat.show(truncate=False)

    os.makedirs("data/reports", exist_ok=True)
    by_cat.coalesce(1).write.mode("overwrite").option("header", True).csv("data/reports/alerts_by_category")
    print("report saved to data/reports/alerts_by_category/")
spark.stop()
