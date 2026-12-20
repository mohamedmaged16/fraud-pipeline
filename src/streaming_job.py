import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               IntegerType, LongType, DoubleType)
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

run_seconds = int(sys.argv[1]) if len(sys.argv) > 1 else None

spark = (SparkSession.builder
         .appName("FraudStreaming")
         .master("local[*]")
         .config("spark.driver.memory", "3g")
         .config("spark.sql.shuffle.partitions", "4")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

threshold = float(open("models/threshold.txt").read())
print("alert threshold =", threshold)

schema = StructType([
    StructField("_c0", IntegerType()),
    StructField("trans_date_trans_time", StringType()),
    StructField("cc_num", LongType()),
    StructField("merchant", StringType()),
    StructField("category", StringType()),
    StructField("amt", DoubleType()),
    StructField("first", StringType()),
    StructField("last", StringType()),
    StructField("gender", StringType()),
    StructField("street", StringType()),
    StructField("city", StringType()),
    StructField("state", StringType()),
    StructField("zip", IntegerType()),
    StructField("lat", DoubleType()),
    StructField("long", DoubleType()),
    StructField("city_pop", IntegerType()),
    StructField("job", StringType()),
    StructField("dob", StringType()),
    StructField("trans_num", StringType()),
    StructField("unix_time", LongType()),
    StructField("merch_lat", DoubleType()),
    StructField("merch_long", DoubleType()),
    StructField("is_fraud", IntegerType()),
])

raw = (spark.readStream.schema(schema)
       .option("header", "false")
       .option("maxFilesPerTrigger", 1)
       .csv("data/stream_in"))

# نفس الـ feature engineering بتاع الـ batch
df = (raw.drop("_c0")
      .withColumn("trans_ts", F.to_timestamp("trans_date_trans_time"))
      .withColumn("dob", F.to_date("dob"))
      .withColumn("hour", F.hour("trans_ts"))
      .withColumn("day_of_week", F.dayofweek("trans_ts"))
      .withColumn("age", F.floor(F.datediff("trans_ts", "dob") / 365.25)))

lat1, lat2 = F.radians("lat"), F.radians("merch_lat")
dlat = lat2 - lat1
dlon = F.radians("merch_long") - F.radians("long")
a = F.sin(dlat / 2) ** 2 + F.cos(lat1) * F.cos(lat2) * F.sin(dlon / 2) ** 2
df = df.withColumn("distance_km", 2 * 6371 * F.asin(F.sqrt(a)))

# تطبيق الموديل المتدرب
model = PipelineModel.load("models/fraud_rf")
scored = (model.transform(df)
          .withColumn("fraud_prob", vector_to_array("probability")[1])
          .withColumn("alert", (F.col("fraud_prob") >= threshold).cast("int"))
          .withColumn("ingest_ts", F.current_timestamp())
          .select("trans_num", "category", "state", "amt", "is_fraud",
                  "fraud_prob", "alert", "ingest_ts"))

# 1) إنذارات لحظية: تتطبع وتتحفظ Parquet
def handle_alerts(batch_df, batch_id):
    alerts = batch_df.filter("alert = 1").persist()
    n = alerts.count()
    if n > 0:
        print(f"\n=== micro-batch {batch_id}: {n} FRAUD ALERT(S) ===")
        alerts.select("trans_num", "category", "state", "amt",
                      F.round("fraud_prob", 3).alias("prob"), "is_fraud").show(20, False)
        alerts.write.mode("append").parquet("data/stream_out/alerts")
    alerts.unpersist()

q1 = (scored.writeStream
      .foreachBatch(handle_alerts)
      .option("checkpointLocation", "data/checkpoints/alerts")
      .start())

# 2) إحصائيات كل 30 ثانية (windowed aggregation)
stats = (scored.withWatermark("ingest_ts", "1 minute")
         .groupBy(F.window("ingest_ts", "30 seconds"))
         .agg(F.count("*").alias("transactions"),
              F.sum("alert").alias("alerts"),
              F.round(F.sum(F.when(F.col("alert") == 1, F.col("amt")).otherwise(0.0)), 2)
               .alias("flagged_amount"))
         .select(F.col("window.start").alias("window_start"),
                 F.col("window.end").alias("window_end"),
                 "transactions", "alerts", "flagged_amount"))

q2 = (stats.writeStream
      .outputMode("update")
      .format("console")
      .option("truncate", "false")
      .option("checkpointLocation", "data/checkpoints/stats")
      .start())

if run_seconds:
    spark.streams.awaitAnyTermination(run_seconds)
    for q in spark.streams.active:
        q.stop()
else:
    spark.streams.awaitAnyTermination()
spark.stop()
