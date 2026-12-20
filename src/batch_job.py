from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .appName("FraudBatch")
         .master("local[*]")
         .getOrCreate())

# 1) قراءة الداتا
df = spark.read.csv("data/raw/fraudTrain.csv", header=True, inferSchema=True)
df.printSchema()
print("rows:", df.count())

# 2) التنظيف
df = df.drop("_c0")
df = df.dropDuplicates(["trans_num"])
df = df.dropna(subset=["amt", "category", "is_fraud", "trans_date_trans_time"])
df = df.withColumn("trans_ts", F.to_timestamp("trans_date_trans_time"))
df = df.withColumn("dob", F.to_date("dob"))

# 3) Feature engineering
df = (df
  .withColumn("hour", F.hour("trans_ts"))
  .withColumn("day_of_week", F.dayofweek("trans_ts"))
  .withColumn("age", F.floor(F.datediff("trans_ts", "dob") / 365.25))
)

lat1, lat2 = F.radians("lat"), F.radians("merch_lat")
dlat = lat2 - lat1
dlon = F.radians("merch_long") - F.radians("long")
a = F.sin(dlat/2)**2 + F.cos(lat1) * F.cos(lat2) * F.sin(dlon/2)**2
df = df.withColumn("distance_km", 2 * 6371 * F.asin(F.sqrt(a)))

# 4) تحليل بـ Spark SQL
df.createOrReplaceTempView("transactions")

spark.sql("""
  SELECT category,
         COUNT(*) AS total,
         SUM(is_fraud) AS frauds,
         ROUND(100 * SUM(is_fraud) / COUNT(*), 2) AS fraud_pct
  FROM transactions
  GROUP BY category
  ORDER BY fraud_pct DESC
""").show()

spark.sql("""
  SELECT hour, COUNT(*) AS total, SUM(is_fraud) AS frauds
  FROM transactions GROUP BY hour ORDER BY hour
""").show(24)

spark.sql("""
  SELECT state, SUM(is_fraud) AS frauds,
         ROUND(SUM(CASE WHEN is_fraud=1 THEN amt END),2) AS fraud_amount
  FROM transactions GROUP BY state ORDER BY frauds DESC LIMIT 10
""").show()

# 5) حفظ الناتج النضيف
df.write.mode("overwrite").parquet("data/processed/transactions")

spark.stop()
