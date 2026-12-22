
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, sum as spark_sum
)
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

# =====================================
# 1. INITIALISATION
# =====================================

spark = SparkSession.builder \
    .appName("FraudDetection_FinalEvaluation") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

print("===== CHARGEMENT DES DONNEES =====")

train_df = spark.read.parquet(
    path + r"\fraud_train_scaled.parquet"
)

test_df = spark.read.parquet(
    path + r"\fraud_test_scaled.parquet"
)

# Reproduire exactement le découpage utilisé
train, validation, internal_test = train_df.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

print("Train :", train.count())
print("Validation :", validation.count())
print("Test indépendant :", test_df.count())

# =====================================
# 2. CHARGEMENT DU MODELE
# =====================================

print("\n===== CHARGEMENT RANDOM FOREST =====")

model_path = path + r"\models\best_random_forest"

model = RandomForestClassificationModel.load(model_path)

print("Modele charge avec succes.")

# =====================================
# 3. EVALUATEUR
# =====================================

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

# =====================================
# 4. OPTIMISATION DU SEUIL
# =====================================

print("\n===== OPTIMISATION DU SEUIL =====")

validation_predictions = model.transform(validation)

probabilities = validation_predictions.select(
    col("label"),
    vector_to_array("probability")[1].alias("fraud_prob")
).cache()

thresholds = [
    0.40, 0.45, 0.50, 0.55, 0.60,
    0.65, 0.70, 0.75, 0.80, 0.85, 0.90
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
        f"Seuil : {threshold:.2f} | "
        f"Precision : {precision:.4f} | "
        f"Recall : {recall:.4f} | "
        f"F1 : {f1:.4f}"
    )

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("\nMEILLEUR SEUIL :", best_threshold)
print("MEILLEUR F1 VALIDATION :", round(best_f1, 4))

probabilities.unpersist()
validation_predictions.unpersist()

# =====================================
# 5. EVALUATION SUR LE VRAI TEST
# =====================================

print("\n===== TEST INDEPENDANT FINAL =====")

test_predictions = model.transform(test_df)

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

print("\n========== RESULTATS FINAUX ==========")

print("Nombre de transactions :", test_df.count())
print("Seuil choisi :", best_threshold)
print("PR-AUC :", round(test_pr_auc, 4))
print("Precision :", round(precision, 4))
print("Recall :", round(recall, 4))
print("F1-score :", round(f1, 4))

print("\nMATRICE DE CONFUSION")
print("TP :", tp)
print("FP :", fp)
print("FN :", fn)
print("TN :", tn)

# =====================================
# 6. SAUVEGARDE DES RESULTATS
# =====================================

output_path = path + r"\models\final_evaluation.txt"

with open(output_path, "w", encoding="utf-8") as f:

    f.write("FINAL RANDOM FOREST EVALUATION\n")
    f.write("Model: Random Forest\n")
    f.write(f"Threshold: {best_threshold}\n")
    f.write(f"PR-AUC: {test_pr_auc}\n")
    f.write(f"Precision: {precision}\n")
    f.write(f"Recall: {recall}\n")
    f.write(f"F1-score: {f1}\n")
    f.write(f"TP: {tp}\n")
    f.write(f"FP: {fp}\n")
    f.write(f"FN: {fn}\n")
    f.write(f"TN: {tn}\n")

print("\nRESULTATS SAUVEGARDES :", output_path)

print("\n===== EVALUATION TERMINEE =====")

spark.stop()
