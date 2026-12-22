from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel

path = r"C:\Users\User\Desktop\archive\models"

spark = SparkSession.builder \
    .appName("VerifySavedFraudModels") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

models = [
    "best_random_forest",
    "comparison_random_forest",
    "random_forest_final"
]

for name in models:
    print("\n==============================")
    print("MODELE :", name)

    model = RandomForestClassificationModel.load(
        path + "\\" + name
    )

    print("Chargement : OK")
    print("Nombre d'arbres :", len(model.trees))
    print("Profondeur maximale :", model.getMaxDepth())
    print("Nombre de classes :", model.numClasses)

spark.stop()
