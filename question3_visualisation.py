"""Question 3 - Visualisations des données clients avec Matplotlib."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


BASE = Path(__file__).resolve().parent
SORTIE = BASE / "resultats"
SORTIE.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "donnees" / "clients.csv")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

axes[0].hist(df["age"], bins=8, color="steelblue", edgecolor="black")
axes[0].set(title="Distribution des âges", xlabel="Âge", ylabel="Nombre de clients")
axes[0].grid(axis="y", alpha=0.3)

axes[1].scatter(df["age"], df["montant_achat"], color="darkorange")
axes[1].set(title="Montant d'achat selon l'âge", xlabel="Âge", ylabel="Montant d'achat (€)")
axes[1].grid(alpha=0.3)

moyennes = df.groupby("ville")["montant_achat"].mean().sort_values()
axes[2].bar(moyennes.index, moyennes.values, color="seagreen")
axes[2].set(title="Montant moyen par ville", xlabel="Ville", ylabel="Montant moyen (€)")
axes[2].tick_params(axis="x", rotation=25)
axes[2].grid(axis="y", alpha=0.3)

fig.tight_layout()
fichier = SORTIE / "graphiques_clients.png"
fig.savefig(fichier, dpi=150)
print(f"Graphiques enregistrés dans : {fichier}")
plt.show()

