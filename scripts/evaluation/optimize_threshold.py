
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, sum as spark_sum
)
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder \
    .appName("FraudDetection_ThresholdOptimization") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

print("===== CHARGEMENT DES DONNEES =====")

df = spark.read.parquet(
    path + r"\fraud_train_scaled.parquet"
)

train, validation, internal_test = df.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

print("Validation :", validation.count())

print("\n===== CHARGEMENT RANDOM FOREST =====")

model = RandomForestClassificationModel.load(
    path + r"\models\comparison_random_forest"
)

print("Modele charge avec succes.")

predictions = model.transform(validation)

probabilities = predictions.select(
    col("label"),
    vector_to_array("probability")[1].alias("fraud_prob")
).cache()

thresholds = [
    round(x / 100, 2)
    for x in range(5, 100, 5)
]

results = []

print("\n===== OPTIMISATION DES SEUILS =====")

for threshold in thresholds:

    classified = probabilities.withColumn(
        "prediction",
        when(
            col("fraud_prob") >= threshold, 1
        ).otherwise(0)
    )

    r = classified.agg(
        spark_sum(when(
            (col("label") == 1) &
            (col("prediction") == 1), 1
        ).otherwise(0)).alias("TP"),

        spark_sum(when(
            (col("label") == 0) &
            (col("prediction") == 1), 1
        ).otherwise(0)).alias("FP"),

        spark_sum(when(
            (col("label") == 1) &
            (col("prediction") == 0), 1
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

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn
    })

    print(
        "Seuil:", threshold,
        "| Precision:", round(precision, 4),
        "| Recall:", round(recall, 4),
        "| F1:", round(f1, 4),
        "| TP:", tp,
        "| FP:", fp,
        "| FN:", fn
    )

best = max(results, key=lambda x: x["f1"])

print("\n===== MEILLEUR SEUIL =====")
print("Threshold :", best["threshold"])
print("Precision :", round(best["precision"], 4))
print("Recall :", round(best["recall"], 4))
print("F1-score :", round(best["f1"], 4))
print("TP :", best["TP"])
print("FP :", best["FP"])
print("FN :", best["FN"])

with open(
    path + r"\best_threshold.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(str(best["threshold"]))

print("\nSeuil sauvegarde dans best_threshold.txt")

probabilities.unpersist()
spark.stop()
