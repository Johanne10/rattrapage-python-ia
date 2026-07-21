"""Question 5 - Étude complète des ventes et régression multiple."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


BASE = Path(__file__).resolve().parent
SORTIE = BASE / "resultats"
SORTIE.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "donnees" / "ventes.csv", parse_dates=["date"])

print(f"Dimensions du jeu de données : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print("\nValeurs manquantes par colonne :")
print(df.isna().sum())
print("\nStatistiques descriptives :")
print(df.describe(include="all"))

variables = ["temperature", "budget_publicitaire", "ventes"]
correlations = df[variables].corr()
print("\nMatrice de corrélation :")
print(correlations.round(3))

fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(variables)), variables, rotation=25, ha="right")
ax.set_yticks(range(len(variables)), variables)
for i in range(len(variables)):
    for j in range(len(variables)):
        ax.text(j, i, f"{correlations.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(image, ax=ax, label="Corrélation")
ax.set_title("Matrice de corrélation des ventes")
fig.tight_layout()
fichier = SORTIE / "matrice_correlation.png"
fig.savefig(fichier, dpi=150)
plt.show()

X = df[["temperature", "budget_publicitaire"]]
y = df["ventes"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
modele = LinearRegression().fit(X_train, y_train)
predictions = modele.predict(X_test)
score = r2_score(y_test, predictions)

print(f"\nR² sur le jeu de test : {score:.3f}")
print("Coefficients du modèle :")
for variable, coefficient in zip(X.columns, modele.coef_):
    print(f"- {variable} : {coefficient:.2f}")
print(f"- constante : {modele.intercept_:.2f}")
print("\nInterprétation :")
print(
    f"Le modèle explique environ {max(0, score) * 100:.1f} % de la variation observée "
    "sur le jeu de test. À autre variable constante, un coefficient positif indique "
    "qu'une hausse de la variable est associée à une hausse des ventes."
)
print(f"Matrice enregistrée dans : {fichier}")

