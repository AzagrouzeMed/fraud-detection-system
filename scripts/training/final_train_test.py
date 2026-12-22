
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    when,
    sum as spark_sum
)

from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array


# ==================================================
# 1. INITIALISATION SPARK
# ==================================================

spark = SparkSession.builder \
    .appName("FraudDetection_FinalEvaluation") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"


try:

    # ==================================================
    # 2. CHARGEMENT DES DONNEES TEST
    # ==================================================

    print("\n===== CHARGEMENT DES DONNEES =====")

    test_path = os.path.join(
        path,
        "fraud_test_scaled.parquet"
    )

    test = spark.read.parquet(test_path)

    print("Nombre de lignes test :", test.count())

    # ==================================================
    # 3. CHARGEMENT DU MODELE OPTIMISE
    # ==================================================

    print("\n===== CHARGEMENT DU MODELE =====")

    model_path = os.path.join(
        path,
        "models",
        "best_random_forest"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Modele introuvable : " + model_path
        )

    model = RandomForestClassificationModel.load(
        model_path
    )

    print("Modele charge :", model_path)

    print("Nombre d'arbres :", model.getNumTrees)

    print("Profondeur maximale :", model.getMaxDepth())

    # ==================================================
    # 4. CHARGEMENT DU SEUIL OPTIMAL
    # ==================================================

    print("\n===== CHARGEMENT DU SEUIL =====")

    threshold_path = os.path.join(
        path,
        "best_threshold.txt"
    )

    if not os.path.exists(threshold_path):
        raise FileNotFoundError(
            "Fichier seuil introuvable : "
            + threshold_path
        )

    with open(
        threshold_path,
        "r",
        encoding="utf-8"
    ) as f:

        threshold = float(f.read().strip())

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Le seuil doit etre compris entre 0 et 1."
        )

    print("Seuil optimal utilise :", threshold)

    # ==================================================
    # 5. PREDICTIONS SUR LE JEU DE TEST
    # ==================================================

    print("\n===== PREDICTIONS SUR TEST =====")

    predictions = model.transform(test)

    predictions.cache()

    print("Predictions terminees.")

    # ==================================================
    # 6. CALCUL DES AUC
    # ==================================================

    print("\n===== CALCUL DES AUC =====")

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR"
    )

    roc_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    pr_auc = pr_evaluator.evaluate(predictions)

    roc_auc = roc_evaluator.evaluate(predictions)

    # ==================================================
    # 7. APPLICATION DU SEUIL OPTIMAL
    # ==================================================

    print("\n===== APPLICATION DU SEUIL =====")

    classified = predictions.select(
        col("label"),

        vector_to_array(
            "probability"
        )[1].alias("fraud_prob")

    ).withColumn(
        "prediction",

        when(
            col("fraud_prob") >= threshold,
            1
        ).otherwise(0)

    ).cache()

    classified.count()

    # ==================================================
    # 8. MATRICE DE CONFUSION
    # ==================================================

    print("\n===== MATRICE DE CONFUSION =====")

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
        ).otherwise(0)).alias("FN"),

        spark_sum(when(
            (col("label") == 0) &
            (col("prediction") == 0), 1
        ).otherwise(0)).alias("TN")

    ).first()

    tp = int(r["TP"] or 0)
    fp = int(r["FP"] or 0)
    fn = int(r["FN"] or 0)
    tn = int(r["TN"] or 0)

    # ==================================================
    # 9. CALCUL DES METRIQUES
    # ==================================================

    print("\n===== CALCUL DES METRIQUES =====")

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    total_test = tp + fp + fn + tn

    accuracy = (
        (tp + tn) / total_test
        if total_test else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0
    )

    # ==================================================
    # 10. AFFICHAGE DES RESULTATS
    # ==================================================

    print("\n======================================")
    print("       RESULTATS FINAUX RANDOM FOREST")
    print("======================================")

    print("\nSeuil utilise :", threshold)

    print("\n===== METRIQUES =====")

    print("PR-AUC       :", round(pr_auc, 4))
    print("ROC-AUC      :", round(roc_auc, 4))
    print("Precision    :", round(precision, 4))
    print("Recall       :", round(recall, 4))
    print("F1-score     :", round(f1, 4))
    print("Accuracy     :", round(accuracy, 4))
    print("Specificity  :", round(specificity, 4))

    print("\n===== MATRICE DE CONFUSION =====")

    print("TP :", tp)
    print("FP :", fp)
    print("FN :", fn)
    print("TN :", tn)

    print("\n===== INTERPRETATION =====")

    print("Fraudes correctement detectees :", tp)
    print("Fausses alertes :", fp)
    print("Fraudes non detectees :", fn)
    print("Transactions normales correctement classees :", tn)

    print("\n======================================")
    print("       EVALUATION TERMINEE")
    print("======================================")

    print("\nModele utilise :", model_path)

    print("Seuil utilise :", threshold)

    # ==================================================
    # 11. NETTOYAGE
    # ==================================================

    classified.unpersist()

    predictions.unpersist()

finally:

    spark.stop()

    print("\nSpark arrete.")
