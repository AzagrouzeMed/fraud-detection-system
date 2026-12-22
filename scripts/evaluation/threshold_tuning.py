
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegressionModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql.functions import col, when, sum as spark_sum

spark = SparkSession.builder \
    .appName("FraudThresholdTuning_V2") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

print("===== CHARGEMENT DU MODELE V2 =====")

model = LogisticRegressionModel.load(
    path + r"\models\logistic_regression_weighted_v2"
)

print("Modele V2 charge avec succes")

print("\n===== RECONSTRUCTION VALIDATION =====")

df_train = spark.read.parquet(
    path + r"\fraud_train_scaled.parquet"
)

train, validation, internal_test = df_train.randomSplit(
    [0.70, 0.15, 0.15],
    seed=42
)

print("Train :", train.count())
print("Validation :", validation.count())
print("Test interne :", internal_test.count())

def prepare_data(data):
    return model.transform(data).select(
        col("label"),
        vector_to_array("probability")[1].alias("fraud_prob")
    ).cache()

val = prepare_data(validation)

def evaluate(data, threshold):

    pred = data.withColumn(
        "prediction",
        when(col("fraud_prob") >= threshold, 1).otherwise(0)
    )

    r = pred.agg(
        spark_sum(when(
            (col("label") == 1) & (col("prediction") == 1), 1
        ).otherwise(0)).alias("TP"),

        spark_sum(when(
            (col("label") == 0) & (col("prediction") == 1), 1
        ).otherwise(0)).alias("FP"),

        spark_sum(when(
            (col("label") == 0) & (col("prediction") == 0), 1
        ).otherwise(0)).alias("TN"),

        spark_sum(when(
            (col("label") == 1) & (col("prediction") == 0), 1
        ).otherwise(0)).alias("FN")
    ).first()

    tp, fp, tn, fn = [
        int(r[x] or 0) for x in ["TP", "FP", "TN", "FN"]
    ]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

thresholds = [
    0.50, 0.40, 0.30, 0.20,
    0.10, 0.05, 0.02, 0.01
]

print("\n===== OPTIMISATION SUR VALIDATION =====")

results = []

for threshold in thresholds:

    result = evaluate(val, threshold)
    results.append(result)

    print(
        "Seuil={:.2f} | TP={} | FP={} | FN={} | "
        "Precision={:.4f} | Recall={:.4f} | F1={:.4f}".format(
            threshold,
            result["TP"],
            result["FP"],
            result["FN"],
            result["precision"],
            result["recall"],
            result["f1"]
        )
    )

best = max(results, key=lambda x: x["f1"])
best_threshold = best["threshold"]

print("\n===== MEILLEUR SEUIL =====")
print("Seuil :", best_threshold)
print("Precision validation :", round(best["precision"], 4))
print("Recall validation :", round(best["recall"], 4))
print("F1 validation :", round(best["f1"], 4))

print("\n===== EVALUATION FINALE SUR TEST =====")

final_df = spark.read.parquet(
    path + r"\fraud_test_scaled.parquet"
)

final_data = prepare_data(final_df)

final_result = evaluate(final_data, best_threshold)

for key, value in final_result.items():
    print(
        key, ":",
        round(value, 4) if isinstance(value, float) else value
    )

print("\n===== FIN DU THRESHOLD TUNING V2 =====")

val.unpersist()
final_data.unpersist()

spark.stop()
