"""Question 1 - Analyse numérique des ventes avec NumPy."""
import numpy as np


ventes = np.array([12, 15, 14, 10, 18, 20, 17, 16, 13, 19, 22, 21, 18, 17, 23])

moyenne = np.mean(ventes)
mediane = np.median(ventes)
ecart_type = np.std(ventes)
ventes_superieures = ventes[ventes > moyenne]
ventes_normalisees = (ventes - moyenne) / ecart_type

print("Tableau NumPy :", ventes)
print(f"Moyenne : {moyenne:.2f}")
print(f"Médiane : {mediane:.2f}")
print(f"Écart-type : {ecart_type:.2f}")
print("Ventes supérieures à la moyenne :", ventes_superieures)
print("Données normalisées (z-score) :")
print(np.round(ventes_normalisees, 3))

