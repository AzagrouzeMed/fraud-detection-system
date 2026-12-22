\# FraudShield – Système intelligent de détection de fraude bancaire



\## 1. Présentation du projet



FraudShield est une application intelligente de détection de fraude bancaire conçue pour analyser les transactions financières et identifier automatiquement les opérations potentiellement frauduleuses grâce au Machine Learning.



Le projet combine les technologies Apache Spark, PySpark MLlib, FastAPI, React.js et PostgreSQL afin de proposer une plateforme interactive de surveillance et d'analyse des transactions bancaires.



\## 2. Technologies utilisées



\- \*\*Frontend :\*\* React.js, Vite, JavaScript, CSS

\- \*\*Backend :\*\* Python, FastAPI

\- \*\*Big Data :\*\* Apache Spark, PySpark

\- \*\*Machine Learning :\*\* Algorithme Random Forest

\- \*\*Base de données :\*\* PostgreSQL

\- \*\*Traitement des données :\*\* Pandas, PyArrow



\## 3. Architecture du système



L'application suit le processus suivant :



1\. L'utilisateur sélectionne une transaction bancaire.

2\. React.js transmet les informations au backend FastAPI.

3\. FastAPI prépare les caractéristiques de la transaction.

4\. Apache Spark applique le StandardScaler enregistré.

5\. Le modèle Random Forest analyse la transaction et prédit sa classe.

6\. Le résultat et les informations de la transaction sont enregistrés dans PostgreSQL.

7\. React.js affiche le résultat de la détection sur l'interface utilisateur.



\## 4. Modèle de Machine Learning



FraudShield utilise un modèle de classification Random Forest développé avec PySpark MLlib.



Caractéristiques principales :



\- 30 variables d'entrée.

\- Deux classes : transaction normale et transaction frauduleuse.

\- Gestion du déséquilibre des classes à l'aide de pondérations.

\- Standardisation des caractéristiques avec un StandardScaler sauvegardé.

\- Utilisation d'un seuil de décision configurable pour la classification.



Le modèle entraîné et le scaler sont enregistrés dans le dossier `models/`.



\## 5. Structure du projet



```text

FraudShield/

│

├── backend/

│   ├── main.py

│   ├── database.py

│   └── schemas.py

│

├── frontend/

│

├── models/

│   ├── best\_random\_forest/

│   ├── scaler/

│   └── best\_random\_forest\_config.txt

│

├── scripts/

│   ├── training/

│   └── evaluation/

│

├── best\_threshold.txt

├── requirements.txt

├── .env.example

├── .gitignore

└── README.md

```



\## 6. Installation et configuration



\### Étape 1 : Cloner le projet



```bash

git clone URL\_DU\_DEPOT\_GITHUB

cd FraudShield

```



\### Étape 2 : Installer les dépendances Python



```bash

python -m pip install -r requirements.txt

```



\### Étape 3 : Configurer PostgreSQL



Créer une base de données nommée :



```text

fraud\_detection

```



Copier le fichier `.env.example` vers `.env`, puis renseigner les informations de connexion à PostgreSQL.



\### Étape 4 : Lancer le backend



Depuis la racine du projet :



```bash

uvicorn backend.main:app --reload

```



\### Étape 5 : Lancer le frontend



Ouvrir un deuxième terminal :



```bash

cd frontend

npm install

npm run dev

```



\## 7. Sécurité et protection des données



\- Le dataset bancaire original n'est pas publié sur GitHub.

\- Les fichiers Parquet générés sont exclus du dépôt.

\- Les identifiants de connexion à PostgreSQL sont gérés avec des variables d'environnement.

\- Les fichiers de configuration contenant des informations confidentielles sont exclus du contrôle de version.



\## 8. Objectif du projet



L'objectif de FraudShield est de démontrer comment les technologies Big Data et le Machine Learning peuvent être intégrés dans une application de détection de fraude bancaire.



Ce projet a été réalisé dans un cadre pédagogique afin de mettre en pratique le traitement des données, l'entraînement d'un modèle de classification, le développement d'une API et la création d'une interface web interactive.

