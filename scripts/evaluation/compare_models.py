
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit, sum as spark_sum
from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
    GBTClassifier
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

spark = SparkSession.builder \
    .appName("FraudDetection_ModelComparison") \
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

print("Train :", train.count())
print("Validation :", validation.count())
print("Test interne :", internal_test.count())

print("\n===== CALCUL DES POIDS =====")

counts = train.groupBy("label").count().collect()
class_counts = {int(r["label"]): r["count"] for r in counts}

n0 = class_counts.get(0, 0)
n1 = class_counts.get(1, 0)
total = n0 + n1

weight0 = total / (2 * n0)
weight1 = total / (2 * n1)

print("Poids normal :", weight0)
print("Poids fraude :", weight1)

train = train.withColumn(
    "classWeight",
    when(col("label") == 1, lit(weight1))
    .otherwise(lit(weight0))
).cache()

validation = validation.cache()

train.count()
validation.count()

models = [
    (
        "Logistic Regression",
        LogisticRegression(
            featuresCol="scaledFeatures",
            labelCol="label",
            weightCol="classWeight",
            maxIter=50,
            regParam=0.01
        )
    ),
    (
        "Decision Tree",
        DecisionTreeClassifier(
            featuresCol="scaledFeatures",
            labelCol="label",
            weightCol="classWeight",
            maxDepth=8
        )
    ),
    (
        "Random Forest",
        RandomForestClassifier(
            featuresCol="scaledFeatures",
            labelCol="label",
            weightCol="classWeight",
            numTrees=100,
            maxDepth=8,
            seed=42
        )
    ),
    (
        "GBT",
        GBTClassifier(
            featuresCol="scaledFeatures",
            labelCol="label",
            weightCol="classWeight",
            maxIter=30,
            maxDepth=5,
            stepSize=0.05,
            seed=42
        )
    )
]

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

results = []

for name, algorithm in models:

    print("\n===================================")
    print("ENTRAINEMENT :", name)
    print("===================================")

    model = algorithm.fit(train)

    predictions = model.transform(validation)

    pr_auc = pr_evaluator.evaluate(predictions)
    roc_auc = roc_evaluator.evaluate(predictions)

    probabilities = predictions.select(
        col("label"),
        vector_to_array("probability")[1].alias("fraud_prob")
    )

    classified = probabilities.withColumn(
        "prediction",
        when(col("fraud_prob") >= 0.50, 1).otherwise(0)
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

    result = {
        "name": name,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn
    }

    results.append(result)

    print("PR-AUC :", round(pr_auc, 4))
    print("ROC-AUC :", round(roc_auc, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("TP :", tp, "| FP :", fp, "| FN :", fn)

    model_name = name.lower().replace(" ", "_")
    model_path = path + r"\models\comparison_" + model_name

    model.write().overwrite().save(model_path)

    print("MODELE SAUVEGARDE :", model_path)

    predictions.unpersist()

print("\n===== CLASSEMENT DES MODELES =====")

results.sort(key=lambda x: x["PR_AUC"], reverse=True)

for i, r in enumerate(results, 1):
    print(
        i, "-", r["name"],
        "| PR-AUC :", round(r["PR_AUC"], 4),
        "| Precision :", round(r["Precision"], 4),
        "| Recall :", round(r["Recall"], 4),
        "| F1 :", round(r["F1"], 4)
    )

print("\n===== COMPARAISON TERMINEE =====")

train.unpersist()
validation.unpersist()

spark.stop()
