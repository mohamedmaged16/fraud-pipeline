from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

spark = (SparkSession.builder
         .appName("FraudThreshold")
         .master("local[*]")
         .config("spark.driver.memory", "3g")
         .getOrCreate())

df = spark.read.parquet("data/processed/transactions")
df = df.withColumn("label", F.col("is_fraud").cast("double"))
_, test = df.randomSplit([0.8, 0.2], seed=42)

model = PipelineModel.load("models/fraud_rf")
pred = (model.transform(test)
        .withColumn("p", vector_to_array("probability")[1])
        .select("label", "p").cache())

results = []
print("threshold | precision | recall |   f1   |  tp |   fp |  fn")
for t in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]:
    r = pred.select(
        F.sum(((F.col("p") >= t) & (F.col("label") == 1)).cast("int")).alias("tp"),
        F.sum(((F.col("p") >= t) & (F.col("label") == 0)).cast("int")).alias("fp"),
        F.sum(((F.col("p") < t) & (F.col("label") == 1)).cast("int")).alias("fn"),
    ).first()
    tp, fp, fn = r["tp"] or 0, r["fp"] or 0, r["fn"] or 0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    results.append((f1, t))
    print(f"{t:9.2f} | {prec:9.3f} | {rec:6.3f} | {f1:6.3f} | {tp:4d} | {fp:5d} | {fn:3d}")

best_f1, best_t = max(results)
print(f"\nbest threshold = {best_t}  (F1 = {best_f1:.3f})")
with open("models/threshold.txt", "w") as f:
    f.write(str(best_t))
spark.stop()
