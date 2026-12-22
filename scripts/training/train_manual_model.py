
import os
import sys
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, sum as spark_sum
)

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array


# ==================================================
# 2. INITIALISATION SPARK
# ==================================================

spark = SparkSession.builder \
    .appName("FraudShield_Manual_RandomForest") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")


try:

    print("\n======================================")
    print(" FRAUDSHIELD - MANUAL MODEL TRAINING")
    print("======================================\n")

    # ==================================================
    # 3. CHARGEMENT DES DONNEES
    # ==================================================

    train_path = str(
        PROJECT_DIR / "fraud_train_scaled.parquet"
    )

    test_path = str(
        PROJECT_DIR / "fraud_test_scaled.parquet"
    )

    model_path = str(
        PROJECT_DIR / "models" / "manual_random_forest"
    )

    print("[1/6] Chargement des donnees...")

    train_df = spark.read.parquet(train_path)
    test_df = spark.read.parquet(test_path)

    print("Train :", train_df.count())
    print("Test  :", test_df.count())

    # Vérification des colonnes nécessaires
    required_columns = {"scaledFeatures", "label"}

    if not required_columns.issubset(set(train_df.columns)):
        raise ValueError(
            "Colonnes manquantes dans les donnees train."
        )

    if not required_columns.issubset(set(test_df.columns)):
        raise ValueError(
            "Colonnes manquantes dans les donnees test."
        )

    # ==================================================
    # 4. CALCUL DES POIDS DE CLASSES
    # ==================================================

    print("\n[2/6] Calcul des poids de classes...")

    class_counts = {
        row["label"]: row["count"]
        for row in train_df.groupBy("label").count().collect()
    }

    normal_count = class_counts.get(0, 0)
    fraud_count = class_counts.get(1, 0)

    if normal_count == 0 or fraud_count == 0:
        raise ValueError(
            "Les deux classes doivent etre presentes dans train."
        )

    total = normal_count + fraud_count

    weight_normal = total / (2.0 * normal_count)
    weight_fraud = total / (2.0 * fraud_count)

    train_df = train_df.withColumn(
        "classWeight",
        when(col("label") == 1, lit(weight_fraud))
        .otherwise(lit(weight_normal))
    )

    print("Transactions normales :", normal_count)
    print("Transactions frauduleuses :", fraud_count)
    print("Poids normal :", weight_normal)
    print("Poids fraude :", weight_fraud)

    # ==================================================
    # 5. ENTRAINEMENT RANDOM FOREST
    # ==================================================

    print("\n[3/6] Entrainement du modele...")

    rf = RandomForestClassifier(
        featuresCol="scaledFeatures",
        labelCol="label",
        predictionCol="prediction",
        probabilityCol="probability",
        rawPredictionCol="rawPrediction",
        weightCol="classWeight",
        numTrees=150,
        maxDepth=12,
        minInstancesPerNode=5,
        seed=42
    )

    model = rf.fit(train_df)

    print("Entrainement termine !")

    # ==================================================
    # 6. EVALUATION SUR TEST
    # ==================================================

    print("\n[4/6] Evaluation du modele...")

    predictions = model.transform(test_df)

    evaluator_pr = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR"
    )

    evaluator_roc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    pr_auc = evaluator_pr.evaluate(predictions)
    roc_auc = evaluator_roc.evaluate(predictions)

    # Seuil de decision
    threshold = 0.5

    predictions = predictions.withColumn(
        "fraudProbability",
        vector_to_array(col("probability"))[1]
    )

    predictions = predictions.withColumn(
        "manualPrediction",
        when(
            col("fraudProbability") >= threshold, 1
        ).otherwise(0)
    )

    # ==================================================
    # 7. CALCUL DES METRIQUES
    # ==================================================

    print("\n[5/6] Calcul des performances...")

    metrics = predictions.agg(
        spark_sum(
            when(
                (col("label") == 1) &
                (col("manualPrediction") == 1), 1
            ).otherwise(0)
        ).alias("TP"),

        spark_sum(
            when(
                (col("label") == 0) &
                (col("manualPrediction") == 1), 1
            ).otherwise(0)
        ).alias("FP"),

        spark_sum(
            when(
                (col("label") == 1) &
                (col("manualPrediction") == 0), 1
            ).otherwise(0)
        ).alias("FN"),

        spark_sum(
            when(
                (col("label") == 0) &
                (col("manualPrediction") == 0), 1
            ).otherwise(0)
        ).alias("TN")
    ).first()

    tp = metrics["TP"]
    fp = metrics["FP"]
    fn = metrics["FN"]
    tn = metrics["TN"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0
    )

    # ==================================================
    # 8. AFFICHAGE DES RESULTATS
    # ==================================================

    print("\n======================================")
    print("       RESULTATS MANUAL MODEL")
    print("======================================")

    print(f"PR-AUC       : {pr_auc:.6f}")
    print(f"ROC-AUC      : {roc_auc:.6f}")
    print(f"Precision    : {precision:.6f}")
    print(f"Recall       : {recall:.6f}")
    print(f"F1-Score     : {f1:.6f}")
    print(f"Accuracy     : {accuracy:.6f}")
    print(f"Specificity  : {specificity:.6f}")

    print("\nMatrice de confusion :")
    print("TP :", tp)
    print("FP :", fp)
    print("FN :", fn)
    print("TN :", tn)

    print("\nThreshold :", threshold)

    # ==================================================
    # 9. SAUVEGARDE DU MODELE
    # ==================================================

    print("\n[6/6] Sauvegarde du modele...")

    model.write().overwrite().save(model_path)

    print("\nModele sauvegarde dans :")
    print(model_path)

    print("\n======================================")
    print(" TRAINING TERMINE AVEC SUCCES")
    print("======================================")

finally:
    spark.stop()
