
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder \
    .appName("Diagnostic_Fraud_Data") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

for name in ["fraud_train_scaled", "fraud_test_scaled"]:

    print("\n==========", name, "==========")

    df = spark.read.parquet(path + "\\" + name + ".parquet")

    total = df.count()

    print("Total transactions :", total)
    print("Répartition des classes :")

    df.groupBy("label").count().orderBy("label").show()

    print("Pourcentage de chaque classe :")

    df.groupBy("label").count().withColumn(
        "percentage",
        col("count") * 100 / total
    ).show()

spark.stop()
