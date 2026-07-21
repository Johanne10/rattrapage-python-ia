"""Question 4 - Régression linéaire : prédire l'achat à partir de l'âge."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE = Path(__file__).resolve().parent
SORTIE = BASE / "resultats"
SORTIE.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "donnees" / "clients.csv")

X = df[["age"]]
y = df["montant_achat"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

modele = LinearRegression()
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)

print(f"R² sur le jeu de test : {r2_score(y_test, predictions):.3f}")
print(f"MSE sur le jeu de test : {mean_squared_error(y_test, predictions):.2f}")
print(f"Équation : montant = {modele.coef_[0]:.2f} × âge + {modele.intercept_:.2f}")

ages = np.linspace(df["age"].min(), df["age"].max(), 100).reshape(-1, 1)
plt.figure(figsize=(8, 5))
plt.scatter(X_train["age"], y_train, label="Entraînement", alpha=0.75)
plt.scatter(X_test["age"], y_test, label="Test", color="darkorange", s=70)
plt.plot(ages, modele.predict(ages), color="crimson", label="Droite de régression")
plt.title("Régression linéaire du montant d'achat selon l'âge")
plt.xlabel("Âge")
plt.ylabel("Montant d'achat (€)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
fichier = SORTIE / "regression_age_achat.png"
plt.savefig(fichier, dpi=150)
print(f"Graphique enregistré dans : {fichier}")
plt.show()

