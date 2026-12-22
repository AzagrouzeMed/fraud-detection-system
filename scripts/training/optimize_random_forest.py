
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, sum as spark_sum
)
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark import StorageLevel
import os

# ==========================================
# 1. INITIALISATION
# ==========================================

spark = SparkSession.builder \
    .appName("RandomForest_Optimization") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

print("===== CHARGEMENT DES DONNEES =====")

df = spark.read.parquet(
    path + r"\fraud_train_scaled.parquet"
)

train, validation, test = df.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

train = train.persist(StorageLevel.MEMORY_AND_DISK)
validation = validation.persist(StorageLevel.MEMORY_AND_DISK)
test = test.persist(StorageLevel.MEMORY_AND_DISK)

print("Train :", train.count())
print("Validation :", validation.count())
print("Test :", test.count())

# ==========================================
# 2. CALCUL DES POIDS
# ==========================================

print("\n===== CALCUL DES POIDS =====")

counts = train.groupBy("label").count().collect()
class_counts = {int(r["label"]): r["count"] for r in counts}

n0 = class_counts[0]
n1 = class_counts[1]
total = n0 + n1

weight0 = total / (2 * n0)
weight1 = total / (2 * n1)

print("Poids normal :", weight0)
print("Poids fraude :", weight1)

train = train.withColumn(
    "classWeight",
    when(col("label") == 1, lit(weight1))
    .otherwise(lit(weight0))
).persist(StorageLevel.MEMORY_AND_DISK)

train.count()

# ==========================================
# 3. EVALUATEUR PR-AUC
# ==========================================

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

# ==========================================
# 4. CONFIGURATIONS A TESTER
# ==========================================

configurations = [
    {"numTrees": 100, "maxDepth": 8, "minInstancesPerNode": 1},
    {"numTrees": 150, "maxDepth": 8, "minInstancesPerNode": 2},
    {"numTrees": 100, "maxDepth": 12, "minInstancesPerNode": 2},
    {"numTrees": 150, "maxDepth": 12, "minInstancesPerNode": 5}
]

results = []
best_model = None
best_pr_auc = -1
best_config = None

# ==========================================
# 5. OPTIMISATION RANDOM FOREST
# ==========================================

for i, config in enumerate(configurations, 1):

    print("\n===================================")
    print("CONFIGURATION :", i)
    print("===================================")

    print(config)

    rf = RandomForestClassifier(
        featuresCol="scaledFeatures",
        labelCol="label",
        weightCol="classWeight",
        numTrees=config["numTrees"],
        maxDepth=config["maxDepth"],
        minInstancesPerNode=config["minInstancesPerNode"],
        seed=42
    )

    model = rf.fit(train)

    predictions = model.transform(validation)

    pr_auc = evaluator.evaluate(predictions)

    print("PR-AUC :", round(pr_auc, 4))

    results.append({
        "config": config,
        "PR_AUC": pr_auc
    })

    if pr_auc > best_pr_auc:
        best_pr_auc = pr_auc
        best_model = model
        best_config = config

    predictions.unpersist() if predictions.is_cached else None

# ==========================================
# 6. MEILLEURE CONFIGURATION
# ==========================================

print("\n===== MEILLEURE CONFIGURATION =====")
print(best_config)
print("Meilleur PR-AUC :", round(best_pr_auc, 4))

# ==========================================
# 7. RECHERCHE DU MEILLEUR SEUIL
# ==========================================

print("\n===== OPTIMISATION DU SEUIL =====")

validation_predictions = best_model.transform(validation)

probabilities = validation_predictions.select(
    col("label"),
    vector_to_array("probability")[1].alias("fraud_prob")
).cache()

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50
]

best_threshold = 0.50
best_f1 = -1

for threshold in thresholds:

    classified = probabilities.withColumn(
        "prediction",
        when(col("fraud_prob") >= threshold, 1).otherwise(0)
    )

    r = classified.agg(
        spark_sum(when(
            (col("label") == 1) & (col("prediction") == 1), 1
        ).otherwise(0)).alias("TP"),

        spark_sum(when(
            (col("label") == 0) & (col("prediction") == 1), 1
        ).otherwise(0)).alias("FP"),

        spark_sum(when(
            (col("label") == 1) & (col("prediction") == 0), 1
        ).otherwise(0)).alias("FN")
    ).first()

    tp = int(r["TP"] or 0)
    fp = int(r["FP"] or 0)
    fn = int(r["FN"] or 0)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        "Seuil :", threshold,
        "| Precision :", round(precision, 4),
        "| Recall :", round(recall, 4),
        "| F1 :", round(f1, 4)
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nMEILLEUR SEUIL :", best_threshold)
print("MEILLEUR F1 VALIDATION :", round(best_f1, 4))

probabilities.unpersist()
validation_predictions.unpersist()

# ==========================================
# 8. EVALUATION FINALE SUR TEST
# ==========================================

print("\n===== EVALUATION FINALE SUR TEST =====")

test_predictions = best_model.transform(test)

test_pr_auc = evaluator.evaluate(test_predictions)

test_probabilities = test_predictions.select(
    col("label"),
    vector_to_array("probability")[1].alias("fraud_prob")
)

classified = test_probabilities.withColumn(
    "prediction",
    when(col("fraud_prob") >= best_threshold, 1).otherwise(0)
)

r = classified.agg(
    spark_sum(when(
        (col("label") == 1) & (col("prediction") == 1), 1
    ).otherwise(0)).alias("TP"),

    spark_sum(when(
        (col("label") == 0) & (col("prediction") == 1), 1
    ).otherwise(0)).alias("FP"),

    spark_sum(when(
        (col("label") == 1) & (col("prediction") == 0), 1
    ).otherwise(0)).alias("FN"),

    spark_sum(when(
        (col("label") == 0) & (col("prediction") == 0), 1
    ).otherwise(0)).alias("TN")
).first()

tp = int(r["TP"] or 0)
fp = int(r["FP"] or 0)
fn = int(r["FN"] or 0)
tn = int(r["TN"] or 0)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n===== RESULTATS FINAUX =====")
print("PR-AUC :", round(test_pr_auc, 4))
print("Precision :", round(precision, 4))
print("Recall :", round(recall, 4))
print("F1-score :", round(f1, 4))

print("\nTP :", tp)
print("FP :", fp)
print("FN :", fn)
print("TN :", tn)

# ==========================================
# 9. SAUVEGARDE DU MODELE
# ==========================================

model_path = path + r"\models\best_random_forest"

best_model.write().overwrite().save(model_path)

print("\nMODELE SAUVEGARDE :", model_path)

# ==========================================
# 10. SAUVEGARDE DES PARAMETRES
# ==========================================

with open(path + r"\models\best_random_forest_config.txt",
          "w", encoding="utf-8") as f:

    f.write("BEST RANDOM FOREST\n")
    f.write(str(best_config) + "\n")
    f.write("Threshold: " + str(best_threshold) + "\n")
    f.write("Validation F1: " + str(best_f1) + "\n")
    f.write("Test PR-AUC: " + str(test_pr_auc) + "\n")
    f.write("Test Precision: " + str(precision) + "\n")
    f.write("Test Recall: " + str(recall) + "\n")
    f.write("Test F1: " + str(f1) + "\n")

print("\n===== OPTIMISATION TERMINEE =====")

train.unpersist()
validation.unpersist()
test.unpersist()

spark.stop()
