
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder \
    .appName("FraudDetection_Weighted_V2") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

path = r"C:\Users\User\Desktop\archive"

print("===== CHARGEMENT DES DONNEES =====")

df = spark.read.parquet(
    path + r"\fraud_train_scaled.parquet"
)

train, validation, test = df.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

print("Train :", train.count())
print("Validation :", validation.count())
print("Test :", test.count())

counts = train.groupBy("label").count().collect()

class_counts = {int(r["label"]): r["count"] for r in counts}

n0 = class_counts.get(0, 0)
n1 = class_counts.get(1, 0)
total = n0 + n1

weight0 = total / (2 * n0)
weight1 = total / (2 * n1)

print("Poids classe normale :", weight0)
print("Poids classe fraude :", weight1)

train = train.withColumn(
    "classWeight",
    when(col("label") == 1, lit(weight1))
    .otherwise(lit(weight0))
)

print("===== ENTRAINEMENT V2 =====")

lr = LogisticRegression(
    featuresCol="scaledFeatures",
    labelCol="label",
    weightCol="classWeight",
    maxIter=50,
    regParam=0.01
)

model = lr.fit(train)

print("===== ENTRAINEMENT TERMINE =====")

model_path = path + r"\models\logistic_regression_weighted_v2"

model.write().overwrite().save(model_path)

print("MODELE V2 SAUVEGARDE :", model_path)

print("===== EVALUATION VALIDATION =====")

predictions = model.transform(validation)

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

pr_auc = evaluator.evaluate(predictions)

print("PR-AUC validation :", pr_auc)

print("===== FIN =====")

spark.stop()
