from pyspark.sql import SparkSession

s = SparkSession.builder.appName("DiagnosticFeatures").master("local[*]").getOrCreate()

for name in ["fraud_train_scaled", "fraud_test_scaled"]:

    print("\n==========", name, "==========")

    d = s.read.parquet(
        r"C:\Users\User\Desktop\archive\\" + name + ".parquet"
    )

    d.printSchema()
    print("Nombre de lignes :", d.count())

    print("Premières valeurs :")
    d.select("scaledFeatures", "label").show(3, truncate=False)

s.stop()