
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, sum as spark_sum
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from pyspark.ml.classification import (
    LogisticRegressionModel,
    DecisionTreeClassificationModel,
    RandomForestClassificationModel,
    GBTClassificationModel
)

import os

# ==================================================
# 1. INITIALISATION
# ==================================================

BASE_PATH = r"C:\Users\User\Desktop\archive"
MODELS_PATH = os.path.join(BASE_PATH, "models")

spark = SparkSession.builder \
    .appName("Evaluation_Comparative_Finale") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("\n===== CHARGEMENT DES DONNEES =====")

train_df = spark.read.parquet(
    os.path.join(BASE_PATH, "fraud_train_scaled.parquet")
)

test_df = spark.read.parquet(
    os.path.join(BASE_PATH, "fraud_test_scaled.parquet")
)

# Reproduire exactement le découpage utilisé auparavant
train, validation, internal_test = train_df.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

validation.cache()
test_df.cache()

print("Train :", train.count())
print("Validation :", validation.count())
print("Test indépendant :", test_df.count())

# ==================================================
# 2. CHARGEMENT DES MODELES DEJA ENTRAINES
# ==================================================

models = [
    (
        "Logistic Regression",
        LogisticRegressionModel,
        "comparison_logistic_regression"
    ),
    (
        "Decision Tree",
        DecisionTreeClassificationModel,
        "comparison_decision_tree"
    ),
    (
        "Random Forest",
        RandomForestClassificationModel,
        "comparison_random_forest"
    ),
    (
        "GBT",
        GBTClassificationModel,
        "comparison_gbt"
    ),
    (
        "Random Forest optimise",
        RandomForestClassificationModel,
        "best_random_forest"
    )
]

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR"
)

thresholds = [round(x * 0.05, 2) for x in range(1, 20)]

results = []

# ==================================================
# 3. FONCTION POUR CALCULER LES METRIQUES
# ==================================================

def calculate_metrics(df, threshold):

    predictions = df.withColumn(
        "prediction_finale",
        when(col("score") >= threshold, 1).otherwise(0)
    )

    values = predictions.agg(
        spark_sum(
            when(
                (col("label") == 1) &
                (col("prediction_finale") == 1), 1
            ).otherwise(0)
        ).alias("TP"),

        spark_sum(
            when(
                (col("label") == 0) &
                (col("prediction_finale") == 1), 1
            ).otherwise(0)
        ).alias("FP"),

        spark_sum(
            when(
                (col("label") == 1) &
                (col("prediction_finale") == 0), 1
            ).otherwise(0)
        ).alias("FN"),

        spark_sum(
            when(
                (col("label") == 0) &
                (col("prediction_finale") == 0), 1
            ).otherwise(0)
        ).alias("TN")
    ).first()

    tp = values["TP"] or 0
    fp = values["FP"] or 0
    fn = values["FN"] or 0
    tn = values["TN"] or 0

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return precision, recall, f1, tp, fp, fn, tn


# ==================================================
# 4. COMPARAISON DES MODELES
# ==================================================

print("\n===== DEBUT DE LA COMPARAISON FINALE =====")

for name, model_class, folder in models:

    print("\n--------------------------------------")
    print("MODELE :", name)
    print("--------------------------------------")

    model_path = os.path.join(MODELS_PATH, folder)

    print("Chargement :", model_path)

    model = model_class.load(model_path)

    # Predictions sur validation
    validation_predictions = model.transform(validation)

    validation_predictions = validation_predictions.withColumn(
        "score",
        vector_to_array(col("probability"))[1]
    ).select("label", "score")

    # Choisir le seuil qui maximise F1 sur validation
    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        precision, recall, f1, tp, fp, fn, tn = calculate_metrics(
            validation_predictions,
            threshold
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("Meilleur seuil validation :", best_threshold)
    print("F1 validation :", round(best_f1, 4))

    # Predictions sur le test independant
    test_predictions = model.transform(test_df)

    pr_auc = evaluator.evaluate(test_predictions)

    test_predictions = test_predictions.withColumn(
        "score",
        vector_to_array(col("probability"))[1]
    ).select("label", "score")

    precision, recall, f1, tp, fp, fn, tn = calculate_metrics(
        test_predictions,
        best_threshold
    )

    print("\n===== RESULTATS SUR TEST =====")
    print("PR-AUC :", round(pr_auc, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("TP :", tp)
    print("FP :", fp)
    print("FN :", fn)
    print("TN :", tn)

    results.append({
        "model": name,
        "threshold": best_threshold,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

# ==================================================
# 5. CLASSEMENT FINAL
# ==================================================

results.sort(
    key=lambda x: x["pr_auc"],
    reverse=True
)

print("\n\n======================================")
print("        CLASSEMENT FINAL")
print("======================================")

for i, result in enumerate(results, 1):

    print(f"\n{i}. {result['model']}")
    print("PR-AUC :", round(result["pr_auc"], 4))
    print("Precision :", round(result["precision"], 4))
    print("Recall :", round(result["recall"], 4))
    print("F1 :", round(result["f1"], 4))
    print("Seuil :", result["threshold"])

# ==================================================
# 6. SAUVEGARDE DES RESULTATS
# ==================================================

output_path = os.path.join(
    MODELS_PATH,
    "evaluation_comparative_finale.txt"
)

with open(output_path, "w", encoding="utf-8") as file:

    file.write("EVALUATION COMPARATIVE FINALE\n\n")

    for i, result in enumerate(results, 1):

        file.write(f"{i}. {result['model']}\n")
        file.write(f"Threshold: {result['threshold']}\n")
        file.write(f"PR-AUC: {result['pr_auc']}\n")
        file.write(f"Precision: {result['precision']}\n")
        file.write(f"Recall: {result['recall']}\n")
        file.write(f"F1-score: {result['f1']}\n")
        file.write(f"TP: {result['TP']}\n")
        file.write(f"FP: {result['FP']}\n")
        file.write(f"FN: {result['FN']}\n")
        file.write(f"TN: {result['TN']}\n\n")

print("\nResultats sauvegardes dans :")
print(output_path)

validation.unpersist()
test_df.unpersist()
spark.stop()

print("\n===== EVALUATION TERMINEE =====")
