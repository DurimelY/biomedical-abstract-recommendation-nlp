# Academic project: NLP Challenge 2, Project 3 — Yohaldère DURIMEL.
# Export from the supplied notebook. Optional submission entry point added for the portfolio.
import os

# 1. Masquer les avertissements système PyTorch et Symlinks Windows
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 2. Désactiver les barres de progression graphiques (évite le plantage LookupError dans Jupyter)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# 3. Charger ensuite vos bibliothèques
import torch
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util

print("Configuration effectuée avec succès !")

# ÉTAPE 1 : Chargement des données et Initialisation du Modèle Neuronal
import re
import html

print("--> Chargement du modèle de langue neuronal SentenceTransformer...")

MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Modèle chargé sur le périphérique : {device}")

# Chargement des jeux de données
corpus_df = pd.read_csv("medrxiv2026_corpus.csv")
queries_df = pd.read_csv("medrxiv2026_reco_queries_train.csv")
qrels_df = pd.read_csv("medrxiv2026_reco_qrels_train.csv")

def nettoyer_texte(texte):
    if not isinstance(texte, str):
        return ""
    texte = html.unescape(texte).lower()
    texte = re.sub(r'</?(?:p|b|i|u|sub|sup|br|em|strong|span|div|ul|ol|li)\b[^>]*>', ' ', texte)
    texte = re.sub(r'[^a-z0-9\s]', ' ', texte)
    return re.sub(r'\s+', ' ', texte).strip()

corpus_df['clean_title'] = corpus_df['title'].apply(nettoyer_texte)
corpus_df['clean_abstract'] = corpus_df['abstract'].apply(nettoyer_texte)
corpus_df['full_text'] = corpus_df['clean_title'] + ". " + corpus_df['clean_abstract']
queries_df['clean_query'] = queries_df['query'].apply(nettoyer_texte)

doc_ids = corpus_df['ID'].values

# ÉTAPE 2 : Encodage Vectoriel Dense (Calcul des Embeddings)
# ------------------------------------------------------------------------------
print("--> Calcul des embeddings denses pour l'ensemble du corpus (5058 articles)...")
# Chaque article est transformé en un vecteur continu de 384 dimensions
corpus_embeddings = model.encode(
    corpus_df['full_text'].tolist(),
    convert_to_tensor=True,
    show_progress_bar=True,
    batch_size=32
)

print("--> Calcul des embeddings denses pour les requêtes...")
query_embeddings = model.encode(
    queries_df['query'].tolist(),
    convert_to_tensor=True,
    show_progress_bar=False,
    batch_size=32
)

print(f"Dimension des embeddings corpus : {corpus_embeddings.shape}")
print(f"Dimension des embeddings requêtes : {query_embeddings.shape}")

# ÉTAPE 3 : Métriques d'évaluation corrigées (nDCG@10 et MRR)
TOP_K = 10

def dcg_at_k(relevances, k=10):
    relevances = np.asarray(relevances, dtype=float)[:k]
    if not relevances.size:
        return 0.
    return np.sum((2**relevances - 1) / np.log2(np.arange(2, relevances.size + 2)))

def ndcg_at_k(relevances, relevances_ideales, k=10):
    """Calcule le nDCG en comparant aux vrais documents pertinents du qrels."""
    idcg = dcg_at_k(sorted(relevances_ideales, reverse=True), k)
    return dcg_at_k(relevances, k) / idcg if idcg else 0.

def rr_at_k(relevances, k=10):
    for i, r in enumerate(relevances[:k]):
        if r > 0:
            return 1.0 / (i + 1)
    return 0.

# Construction de la vérité terrain
qrels_dict = {}
for q_id, d_id, rel in qrels_df[['query_id', 'ID', 'relevance']].itertuples(index=False):
    qrels_dict.setdefault(q_id, {})[d_id] = rel

# Split train (80%) / dev (20%) identique au Script 1
rng = np.random.RandomState(42)
perm = rng.permutation(len(queries_df))
n_dev = int(0.2 * len(perm))
DEV, TRAIN = np.sort(perm[:n_dev]), np.sort(perm[n_dev:])
print(f"{len(TRAIN)} requêtes pour régler, {len(DEV)} pour valider")

# ÉTAPE 4 : Calcul de Similarité Cosinus et Évaluation
print("--> Évaluation de la recherche sémantique...")

# Matrice de scores Cosine Similarity (nb_requêtes x nb_documents)
cosine_scores = util.cos_sim(query_embeddings, corpus_embeddings).cpu().numpy()

def evaluer_dense(S, positions):
    nd, rr = [], []
    for i in positions:
        q_id = queries_df.loc[i, 'query_id']
        top = np.argsort(-S[i], kind="stable")[:TOP_K]
        rels = [qrels_dict[q_id].get(d, 0) for d in doc_ids[top]]
        nd.append(ndcg_at_k(rels, list(qrels_dict[q_id].values()), TOP_K))
        rr.append(rr_at_k(rels, TOP_K))
    return {"nDCG@10": round(float(np.mean(nd)), 4), "MRR": round(float(np.mean(rr)), 4)}

res_deep_train = evaluer_dense(cosine_scores, TRAIN)
res_deep_dev = evaluer_dense(cosine_scores, DEV)

print("\n" + "="*50)
print(f"Deep Learning ({MODEL_NAME}) réglage   :", res_deep_train)
print(f"Deep Learning ({MODEL_NAME}) validation:", res_deep_dev)
print("="*50 + "\n")

# ÉTAPE 5 : Génération du Fichier de Soumission Final (Test Set)

def generer_predictions_test_deep(fichier_test_queries, fichier_sortie="Groupe5_Projet3_Script2_DeepLearning.csv"):
    """
    Calcule les recommandations sémantiques pour le jeu de test officiel
    et exporte le CSV exact demandé par le sujet : (query_id, ID, rank)
    """
    test_queries_df = pd.read_csv(fichier_test_queries)
    
    # Encodage des requêtes de test
    test_query_embeddings = model.encode(
        test_queries_df['query'].tolist(),
        convert_to_tensor=True,
        show_progress_bar=False
    )

    resultats = []
    for idx, row in test_queries_df.iterrows():
        q_id = row['query_id']
        cosine_scores = util.cos_sim(test_query_embeddings[idx], corpus_embeddings)[0]
        top_results = torch.topk(cosine_scores, k=TOP_K)
        top10_indices = top_results.indices.cpu().numpy()
        
        for rank_position, doc_idx in enumerate(top10_indices, start=1):
            doc_id = corpus_df.iloc[doc_idx]['ID']
            resultats.append({
                'query_id': q_id,
                'ID': doc_id,
                'rank': rank_position
            })
            
    df_resultats = pd.DataFrame(resultats)
    df_resultats.to_csv(fichier_sortie, index=False)
    print(f"Fichier de recommandation Deep Learning généré avec succès : {fichier_sortie}")

# Portfolio addition: call the original prediction function when a test file is supplied.
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        generer_predictions_test_deep(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else 'results/semantic_predictions.csv')
