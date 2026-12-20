from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

spark = (SparkSession.builder
         .appName("FraudTrain")
         .master("local[*]")
         .config("spark.driver.memory", "3g")
         .getOrCreate())

df = spark.read.parquet("data/processed/transactions")
df = df.withColumn("label", F.col("is_fraud").cast("double"))

# 1) الـ imbalance: وزن لكل صف (الاحتيال نادر، فنزود وزنه)
total = df.count()
frauds = df.filter("label = 1").count()
w_fraud = (total - frauds) / frauds
df = df.withColumn("weight", F.when(F.col("label") == 1, w_fraud).otherwise(1.0))
print(f"total={total} frauds={frauds} fraud_weight={w_fraud:.1f}")

# 2) تقسيم train/test
train, test = df.randomSplit([0.8, 0.2], seed=42)

# 3) الـ features
cat_cols = ["category", "gender"]
num_cols = ["amt", "hour", "day_of_week", "age", "distance_km", "city_pop"]

indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_cols]
encoders = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_vec") for c in cat_cols]
assembler = VectorAssembler(inputCols=num_cols + [c + "_vec" for c in cat_cols],
                            outputCol="features", handleInvalid="skip")

rf = RandomForestClassifier(featuresCol="features", labelCol="label",
                            weightCol="weight", numTrees=50, maxDepth=8, seed=42)

pipeline = Pipeline(stages=indexers + encoders + [assembler, rf])

# 4) التدريب
model = pipeline.fit(train)

# 5) التقييم
pred = model.transform(test)
auc_pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR").evaluate(pred)
auc_roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC").evaluate(pred)
print(f"AUC-PR = {auc_pr:.4f}   AUC-ROC = {auc_roc:.4f}")

mc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
print("Precision(fraud):", mc.evaluate(pred, {mc.metricName: "precisionByLabel", mc.metricLabel: 1.0}))
print("Recall(fraud):   ", mc.evaluate(pred, {mc.metricName: "recallByLabel", mc.metricLabel: 1.0}))
print("F1(fraud):       ", mc.evaluate(pred, {mc.metricName: "fMeasureByLabel", mc.metricLabel: 1.0}))

pred.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

# 6) حفظ الموديل
model.write().overwrite().save("models/fraud_rf")
print("model saved to models/fraud_rf")
spark.stop()
