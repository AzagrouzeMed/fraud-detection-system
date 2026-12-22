
import csv
import os
from collections import Counter

# ==========================================
# 1. CHEMIN DU DATASET
# ==========================================

# fichier = r"C:\Users\User\Downloads\archive (2)\creditcard.csv"
fichier = r"C:\Users\User\Desktop\archive\creditcard.csv"
# ==========================================
# 2. VERIFICATION DU FICHIER
# ==========================================

if not os.path.exists(fichier):
    print("ERREUR : Le fichier creditcard.csv est introuvable.")
    exit()

print("===== ANALYSE DU DATASET =====")

# Taille du fichier
taille = os.path.getsize(fichier) / (1024 * 1024)
print(f"\nTaille du fichier : {taille:.2f} MB")

# ==========================================
# 3. INITIALISATION DES VARIABLES
# ==========================================

nombre_lignes = 0
colonnes = []

classes = Counter()
valeurs_manquantes = Counter()

lignes_vues = set()
lignes_dupliquees = set()

doublons = 0
doublons_par_classe = Counter()

# ==========================================
# 4. LECTURE DU FICHIER CSV
# ==========================================

with open(fichier, "r", encoding="utf-8", newline="") as file:

    lecteur = csv.reader(file)

    # Lire l'en-tête
    colonnes = next(lecteur)

    # Position de la colonne Class
    index_class = colonnes.index("Class")

    # Parcourir les lignes
    for ligne in lecteur:

        nombre_lignes += 1

        # Vérifier le nombre de colonnes
        if len(ligne) != len(colonnes):
            print("Ligne avec une structure incorrecte :", nombre_lignes)
            continue

        # ======================================
        # 5. ANALYSE DES CLASSES
        # ======================================

        classe = ligne[index_class]
        classes[classe] += 1

        # ======================================
        # 6. DETECTION DES VALEURS MANQUANTES
        # ======================================

        for i, valeur in enumerate(ligne):

            if valeur.strip() == "":
                valeurs_manquantes[colonnes[i]] += 1

        # ======================================
        # 7. DETECTION DES DOUBLONS
        # ======================================

        ligne_tuple = tuple(ligne)

        if ligne_tuple in lignes_vues:

            doublons += 1

            lignes_dupliquees.add(ligne_tuple)

            doublons_par_classe[classe] += 1

        else:

            lignes_vues.add(ligne_tuple)


# ==========================================
# 8. AFFICHER LA STRUCTURE DU DATASET
# ==========================================

print("\n===== STRUCTURE =====")

print("Nombre de lignes :", nombre_lignes)
print("Nombre de colonnes :", len(colonnes))
print("Colonnes :", colonnes)


# ==========================================
# 9. AFFICHER LA DISTRIBUTION DES CLASSES
# ==========================================

print("\n===== CLASSES =====")

for classe, nombre in sorted(classes.items()):

    pourcentage = (nombre / nombre_lignes) * 100

    if classe == "0":
        nom = "Transactions normales"
    elif classe == "1":
        nom = "Transactions frauduleuses"
    else:
        nom = "Classe inconnue"

    print(f"{nom} ({classe}) : {nombre}")
    print(f"Pourcentage : {pourcentage:.4f} %")


# ==========================================
# 10. AFFICHER LES VALEURS MANQUANTES
# ==========================================

print("\n===== VALEURS MANQUANTES =====")

if len(valeurs_manquantes) == 0:

    print("Aucune valeur manquante.")

else:

    for colonne, nombre in valeurs_manquantes.items():

        print(f"{colonne} : {nombre} valeurs manquantes")


# ==========================================
# 11. AFFICHER LES DOUBLONS
# ==========================================

print("\n===== DOUBLONS =====")

print("Nombre d'occurrences dupliquées :", doublons)


# ==========================================
# 12. ANALYSE DETAILLEE DES DOUBLONS
# ==========================================

print("\n===== ANALYSE DETAILLEE DES DOUBLONS =====")

print("Groupes de lignes dupliquées :", len(lignes_dupliquees))

print(
    "Occurrences dupliquées normales :",
    doublons_par_classe["0"]
)

print(
    "Occurrences dupliquées frauduleuses :",
    doublons_par_classe["1"]
)


# ==========================================
# 13. FIN DE L'ANALYSE
# ==========================================

print("\n===== FIN DE L'ANALYSE =====")
