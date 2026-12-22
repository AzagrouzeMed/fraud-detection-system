
import os
import sys

# ==================================================
# CONFIGURATION PYTHON ET SPARK
# ==================================================

os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# ==================================================
# IMPORTS
# ==================================================

import pandas as pd

from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassificationModel
from pyspark.ml.feature import StandardScalerModel
from pyspark.ml.linalg import Vectors

from backend.schemas import TransactionInput, PredictionResponse
from backend.database import (
    create_table,
    save_transaction,
    get_all_transactions
)

# ==================================================
# CHEMINS DU PROJET
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "manual_random_forest"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "models", "scaler"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "best_threshold.txt"
)

DATASET_PATH = os.path.join(
    BASE_DIR, "creditcard.csv"
)

# ==================================================
# VARIABLES DU DATASET
# ==================================================

FEATURE_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

DATASET_COLUMNS = FEATURE_COLUMNS + ["Class"]

dataset_df = None

# ==================================================
# CHARGEMENT DU SEUIL OPTIMAL
# ==================================================

if not os.path.isfile(THRESHOLD_PATH):
    raise FileNotFoundError(
        f"Fichier du seuil introuvable : {THRESHOLD_PATH}"
    )

THRESHOLD = 0.5

if not 0 <= THRESHOLD <= 1:
    raise ValueError("Seuil invalide.")

print(f"Seuil de classification chargé : {THRESHOLD}")

# ==================================================
# INITIALISATION FASTAPI
# ==================================================

app = FastAPI(
    title="Bank Fraud Detection API",
    description="API de détection de fraude bancaire avec Spark et Random Forest",
    version="1.1.0"
)

# ==================================================
# CONFIGURATION CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==================================================
# INITIALISATION SPARK
# ==================================================

spark = (
    SparkSession.builder
    .appName("FraudDetectionAPI")
    .master("local[*]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .getOrCreate()
)

# ==================================================
# CHARGEMENT DES MODELES
# ==================================================

if not os.path.isdir(MODEL_PATH):
    raise FileNotFoundError(
        f"Modèle Random Forest introuvable : {MODEL_PATH}"
    )

if not os.path.isdir(SCALER_PATH):
    raise FileNotFoundError(
        f"Scaler introuvable : {SCALER_PATH}"
    )

model = RandomForestClassificationModel.load(MODEL_PATH)
scaler = StandardScalerModel.load(SCALER_PATH)

print("Modèle Random Forest chargé avec succès.")
print("Scaler chargé avec succès.")

# ==================================================
# DEMARRAGE DE L'API
# ==================================================

@app.on_event("startup")
def startup():

    global dataset_df

    create_table()

    print("Connexion PostgreSQL initialisée.")

    # Chargement du dataset une seule fois
    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET_PATH}"
        )

    dataset_df = pd.read_csv(
        DATASET_PATH,
        usecols=DATASET_COLUMNS
    )

    print(
        f"Dataset chargé : {len(dataset_df)} transactions."
    )

# ==================================================
# ROUTE ACCUEIL
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Bank Fraud Detection API is running",
        "status": "active",
        "threshold": THRESHOLD
    }

# ==================================================
# LISTE DES TRANSACTIONS DU DATASET
# ==================================================

@app.get("/dataset/transactions")
def get_dataset_transactions(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    class_filter: Optional[int] = Query(None, ge=0, le=1)
):

    if dataset_df is None:
        raise HTTPException(
            status_code=503,
            detail="Dataset non encore chargé."
        )

    try:

        data = dataset_df

        # Filtrage facultatif pour les tests
        if class_filter is not None:
            data = data[data["Class"] == class_filter]

        total = len(data)

        page = data.iloc[offset:offset + limit]

        items = []

        for index, row in page.iterrows():

            items.append({
                "id": int(index) + 1,
                "Time": float(row["Time"]),
                "Amount": float(row["Amount"])
            })

        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==================================================
# RECUPERATION D'UNE TRANSACTION COMPLETE
# ==================================================

@app.get("/dataset/transactions/{transaction_id}")
def get_dataset_transaction(transaction_id: int):

    if dataset_df is None:
        raise HTTPException(
            status_code=503,
            detail="Dataset non encore chargé."
        )

    if transaction_id < 1 or transaction_id > len(dataset_df):
        raise HTTPException(
            status_code=404,
            detail="Transaction introuvable."
        )

    try:

        row = dataset_df.iloc[transaction_id - 1]

        transaction = {
            column: float(row[column])
            for column in FEATURE_COLUMNS
        }

        return {
            "id": transaction_id,
            "transaction": transaction
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==================================================
# PREDICTION DE FRAUDE
# ==================================================

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionInput):

    try:

        # 1. Préparation des caractéristiques
        values = [
            transaction.Time,
            *[
                getattr(transaction, f"V{i}")
                for i in range(1, 29)
            ],
            transaction.Amount
        ]

        # 2. Création du DataFrame Spark
        raw_df = spark.createDataFrame(
            [(Vectors.dense(values),)],
            ["features"]
        )

        # 3. Normalisation avec le scaler entraîné
        scaled_df = scaler.transform(raw_df)

        # 4. Prédiction avec le modèle Random Forest
        prediction_df = model.transform(scaled_df)

        # 5. Récupération de la probabilité
        result = prediction_df.select("probability").first()

        # 6. Probabilité de fraude
        fraud_probability = float(result["probability"][1])

        # 7. Application du seuil optimal
        prediction = (
            1 if fraud_probability >= THRESHOLD else 0
        )

        # 8. Interprétation du résultat
        label = (
            "Frauduleuse"
            if prediction == 1
            else "Normale"
        )

        # 9. Sauvegarde dans PostgreSQL
        save_transaction(
            transaction.Time,
            transaction.Amount,
            prediction,
            fraud_probability,
            label
        )

        # 10. Réponse de l'API
        return PredictionResponse(
            prediction=prediction,
            result=label,
            fraud_probability=fraud_probability,
            message="Prédiction effectuée avec succès"
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==================================================
# HISTORIQUE DES TRANSACTIONS
# ==================================================

@app.get("/transactions")
def transactions():

    try:
        return get_all_transactions()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# ==================================================
# STATISTIQUES
# ==================================================

@app.get("/stats")
def statistics():

    try:

        records = get_all_transactions()

        total = len(records)

        frauds = sum(
            1 for r in records
            if r["prediction"] == 1
        )

        normals = total - frauds

        fraud_rate = (
            round(frauds / total * 100, 2)
            if total > 0
            else 0
        )

        return {
            "total_transactions": total,
            "fraud_transactions": frauds,
            "normal_transactions": normals,
            "fraud_rate": fraud_rate
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
