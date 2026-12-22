import os
import sys

python_exe = r"C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe"

os.environ["PYSPARK_PYTHON"] = python_exe
os.environ["PYSPARK_DRIVER_PYTHON"] = python_exe

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import ArrayType, DoubleType

s = (
    SparkSession.builder
    .appName("VerifyMeanNoArrow")
    .master("local[*]")
    .config("spark.pyspark.python", python_exe)
    .config("spark.pyspark.driver.python", python_exe)
    .getOrCreate()
)

print("Python utilise :", sys.executable)

to_array = F.udf(
    lambda v: [float(x) for x in v] if v is not None else None,
    ArrayType(DoubleType())
)

for name in ["fraud_train_scaled", "fraud_test_scaled"]:
    path = r"C:\Users\User\Desktop\archive\\" + name + ".parquet"

    d = s.read.parquet(path).withColumn("v", to_array("scaledFeatures"))

    print("\n==========", name, "==========")

    stats = d.agg(*[
        F.avg(F.col("v")[i]).alias("feature_" + str(i + 1))
        for i in range(30)
    ])

    stats.show(truncate=False)

s.stop()
