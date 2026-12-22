
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.functions import vector_to_array

s = SparkSession.builder.appName("VerifyStd").master("local[*]").getOrCreate()

for name in ["fraud_train_scaled", "fraud_test_scaled"]:

    path = r"C:\Users\User\Desktop\archive\\" + name + ".parquet"

    d = s.read.parquet(path).withColumn(
        "v", vector_to_array("scaledFeatures")
    )

    print("\n==========", name, "==========")

    stats = d.agg(*[
        F.stddev_samp(F.col("v")[i]).alias("feature_" + str(i + 1))
        for i in range(30)
    ])

    stats.show(truncate=False)

s.stop()
