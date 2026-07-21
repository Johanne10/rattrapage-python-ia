"""Question 2 - Manipulation des données clients avec Pandas."""
from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "donnees" / "clients.csv")

print(f"Nombre total de clients : {len(df)}")
print("\nCinq premières lignes :")
print(df.head())
print("\nStatistiques descriptives :")
print(df.describe())

moyennes_ville = df.groupby("ville")["montant_achat"].mean().sort_values(ascending=False)
print("\nMontant moyen des achats par ville :")
print(moyennes_ville.round(2))

clients_premium = df[df["montant_achat"] > 500].copy()
sortie = BASE / "clients_premium.csv"
clients_premium.to_csv(sortie, index=False)
print(f"\n{len(clients_premium)} clients premium enregistrés dans : {sortie}")

