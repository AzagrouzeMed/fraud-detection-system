
from pyspark.sql import SparkSession
from pyspark.ml.functions import vector_to_array
from pyspark.sql.functions import col, size

spark = SparkSession.builder \
    .appName("Diagnostic_Scaling_Fraud") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

path = r"C:\Users\User\Desktop\archive"

for name in ["fraud_train_scaled", "fraud_test_scaled"]:

    print("\n==========", name, "==========")

    df = spark.read.parquet(path + "\\" + name + ".parquet")

    print("\n--- SCHEMA COMPLET ---")
    df.printSchema()

    print("\n--- COLONNES DISPONIBLES ---")
    print(df.columns)

    if "scaledFeatures" in df.columns:

        print("\n--- TYPE ET TAILLE DU VECTEUR ---")
        df.select(
            size(vector_to_array(col("scaledFeatures"))).alias("vector_size")
        ).show(5, truncate=False)

        print("\n--- EXEMPLES DE VALEURS NORMALISEES ---")
        df.select(
            vector_to_array(col("scaledFeatures")).alias("features")
        ).show(5, truncate=False)

    else:
        print("\nATTENTION : scaledFeatures est absente !")

spark.stop()

