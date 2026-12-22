from pyspark.sql import SparkSession
import math

spark = SparkSession.builder \
    .appName("Verify_Std_No_PyArrow") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

base = r"C:\Users\User\Desktop\archive"

for name in ["fraud_train_scaled", "fraud_test_scaled"]:

    print("\n==========", name, "==========")

    df = spark.read.parquet(base + "\\" + name + ".parquet")

    def calculate(partition):
        count = 0
        sums = [0.0] * 30
        squares = [0.0] * 30

        for row in partition:
            values = row[0].toArray()
            count += 1

            for i in range(30):
                sums[i] += values[i]
                squares[i] += values[i] * values[i]

        if count:
            yield (count, sums, squares)

    results = df.select("scaledFeatures").rdd.mapPartitions(calculate).collect()

    n = sum(x[0] for x in results)
    sums = [sum(x[1][i] for x in results) for i in range(30)]
    squares = [sum(x[2][i] for x in results) for i in range(30)]

    print("Nombre de lignes :", n)
    print("\nFeature | Moyenne | Ecart-type")

    for i in range(30):
        mean = sums[i] / n
        variance = (squares[i] - sums[i] ** 2 / n) / (n - 1)
        std = math.sqrt(max(0, variance))

        print(f"{i+1:7} | {mean:10.6f} | {std:10.6f}")

spark.stop()
