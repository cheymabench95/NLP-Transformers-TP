import torch
from transformers import GPT2Model
from sklearn.decomposition import PCA
import plotly.express as px
import pandas as pd
from pathlib import Path

# Reproductibilité
torch.manual_seed(42)

# Chargement du modèle GPT-2
model = GPT2Model.from_pretrained("gpt2")
model.eval()

# ==========================================
# Question 1 : Encodages positionnels
# ==========================================

position_embeddings = model.wpe.weight.detach().cpu().numpy()

print("=== Question 1 : Encodages positionnels ===")
print("Dimensions :", position_embeddings.shape)
print("Nombre de positions :", position_embeddings.shape[0])
print("Dimension des embeddings :", position_embeddings.shape[1])

# Dossier de sauvegarde des graphiques
output_dir = Path(__file__).parent


# Fonction de visualisation des embeddings
def visualize_positions(n_positions):

    # Sélection des premières positions
    embeddings = position_embeddings[:n_positions]

    # Réduction de dimension avec PCA
    pca = PCA(n_components=2, random_state=42)
    reduced_embeddings = pca.fit_transform(embeddings)

    # Création du DataFrame
    df = pd.DataFrame({
        "PC1": reduced_embeddings[:, 0],
        "PC2": reduced_embeddings[:, 1],
        "Position": range(n_positions)
    })

    # Création du graphique interactif
    fig = px.scatter(
        df,
        x="PC1",
        y="PC2",
        color="Position",
        hover_data=["Position"],
        title=f"PCA des {n_positions} premières positions",
        color_continuous_scale="Viridis",
        labels={
            "PC1": "Première composante principale",
            "PC2": "Deuxième composante principale"
        }
    )

    fig.update_traces(marker=dict(size=9))

    # Sauvegarde du graphique
    output_file = output_dir / f"positions_{n_positions}.html"
    fig.write_html(str(output_file))

    # Affichage des résultats
    print("Graphique enregistré :", output_file)

    print("Variance expliquée par PC1 :",
          pca.explained_variance_ratio_[0])

    print("Variance expliquée par PC2 :",
          pca.explained_variance_ratio_[1])

    print("Variance totale expliquée :",
          pca.explained_variance_ratio_.sum())

    print(f"Pourcentage de variance conservée : "
          f"{pca.explained_variance_ratio_.sum() * 100:.2f} %")

    print("n_embd :", model.config.n_embd)
    print("n_positions :", model.config.n_positions)

# ==========================================
# Question 2 : PCA sur 50 positions
# ==========================================

print("\n=== Question 2 : PCA sur 50 positions ===")

visualize_positions(50)


# ==========================================
# Question 3 : PCA sur 200 positions
# ==========================================

print("\n=== Question 3 : PCA sur 200 positions ===")

visualize_positions(200)

print("\n=== Fin de l'exercice 2 ===")
