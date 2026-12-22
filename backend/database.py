import os
import psycopg2
from psycopg2.extras import RealDictCursor

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "database": os.getenv("DB_NAME", "fraud_detection"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "")
}


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def create_table():
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    id SERIAL PRIMARY KEY,
                    transaction_time FLOAT NOT NULL,
                    amount FLOAT NOT NULL,
                    prediction INTEGER NOT NULL,
                    fraud_probability FLOAT,
                    result VARCHAR(50) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)


def save_transaction(transaction_time, amount, prediction,
                     fraud_probability, result):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO transactions (
                    transaction_time, amount, prediction,
                    fraud_probability, result
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
            """, (
                transaction_time, amount, prediction,
                fraud_probability, result
            ))
            return cursor.fetchone()[0]


def get_all_transactions():
    with get_connection() as connection:
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT * FROM transactions
                ORDER BY created_at DESC
            """)
            return cursor.fetchall()
