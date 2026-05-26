# -*- coding: utf-8 -*-
"""
Pipeline d'analyse RFM et Market Basket Analysis
Auteurs : Yassine Ezzedine & Chahin Lahirech - FSEGN
Description : Segmentation client (K-Means) + Règles d'association (Apriori)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules
from datetime import datetime, timedelta
import warnings, os

warnings.filterwarnings('ignore')
np.random.seed(42)

# =============================================================================
# PHASE 1 : CHARGEMENT OU GÉNÉRATION DES DONNÉES
# =============================================================================

def generer_jeu_donnees():
    """Génère un jeu de transactions synthétique réaliste pour démonstration."""
    n_customers = 500
    customers = np.random.randint(12345, 18999, size=n_customers)

    # Catalogue de 50 produits
    produits = {
        '85123A': ('WHITE HANGING HEART T-LIGHT HOLDER', 2.95),
        '71053': ('WHITE METAL LANTERN', 3.39),
        '84406B': ('CREAM CUPID HEARTS COAT HANGER', 2.75),
        '84029E': ('RED WOOLLY HOTTIE WHITE HEART', 3.75),
        '84077': ('SET OF 3 CAKE TINS PANTRY', 4.95),
        '21730': ('GLASS STAR FROSTED T-LIGHT HOLDER', 4.25),
        '22699': ('ROSES REGENCY TEACUP AND SAUCER', 5.95),
        '22720': ('SET OF 3 REGENCY PLACEMATS', 6.50),
        '23203': ('SET OF 4 NAPKINS ORANGE TART', 3.95),
        '23298': ('SET OF 6 TEA SPOONS WOOD', 4.25),
        '23300': ('SET OF 12 COLOURING PENCILS', 2.49),
        '23301': ('GARDENERS KNEELING PAD CUP OF TEA', 3.29),
        '23302': ('SET OF 2 TEA TOWELS', 3.95),
        '23303': ('KITCHEN SCALES', 9.95),
        '23304': ('WOODEN OVEN SPOON', 1.95),
        '23305': ('SET OF 6 SPICE JARS', 4.95),
        '23306': ('GLASS CLOCK', 12.95),
        '23307': ('SET OF 4 KNIFE ORGANISER', 5.49),
        '23308': ('WOODEN PICTURE FRAME 8x10', 6.95),
        '23309': ('BATHROOM METAL SIGN', 3.49),
        '23310': ('SET OF 3 SKETCH BOOKS', 4.50),
        '23311': ('PACK OF 12 TRADITION CANDLES', 7.95),
        '23312': ('HANGING METAL HEART LANTERN', 8.50),
        '23313': ('SET OF 4 BUTTERFLY BOOKMARKS', 2.95),
        '23314': ('CERAMIC HEART TRINKET BOX', 4.95),
        '23315': ('WOODEN TOOL BOX', 12.50),
        '23316': ('SET OF 6 CUPCAKES CASES', 1.95),
        '23317': ('GLASS PENDULUM CLOCK', 18.95),
        '23318': ('SET OF 3 WICKER BASKETS', 9.95),
        '23319': ('FLORAL SEED PACKET SET', 3.95),
        '23320': ('PAPER CHAIN KIT 50 CHRISTMAS', 4.25),
        '23321': ('SMALL DOLL HOUSE FURNITURE', 7.95),
        '23322': ('WOODEN STAR DECORATION', 3.49),
        '23323': ('SET 12 TEA COLOURING PENCILS', 3.25),
        '23324': ('TRAVEL SEWING KIT', 4.50),
        '23325': ('SET 10 FRIDGE MAGNETS', 3.95),
        '23326': ('RED RETROSPOT BISCUIT TIN', 6.95),
        '23327': ('BLUE POLKADOT MUG', 4.95),
        '23328': ('GREEN POLKADOT MUG', 4.95),
        '23329': ('YELLOW POLKADOT MUG', 4.95),
        '23330': ('PINK POLKADOT MUG', 4.95),
        '23331': ('ROSE COTTON HAND TOWEL', 3.95),
        '23332': ('LAVENDER COTTON HAND TOWEL', 3.95),
        '23333': ('SET 3 SILVER COASTERS', 4.25),
        '23334': ('METAL SIGN WORLD MAP', 6.95),
        '23335': ('WOODEN HEART CHRISTMAS', 2.95),
        '23336': ('SET OF 10 NAPKIN RINGS', 5.95),
        '23337': ('GLASS BAUBLE CHRISTMAS', 3.95),
        '23338': ('HAND WARMER OWL DESIGN', 4.25),
        '23339': ('SET 2 TIE DYE NOTEBOOKS', 3.49),
    }
    codes = list(produits.keys())
    descriptions = {k: v[0] for k, v in produits.items()}
    prix = {k: v[1] for k, v in produits.items()}

    pays = ['United Kingdom'] * 85 + ['France', 'Germany', 'Netherlands',
            'USA', 'Spain', 'Italy', 'Belgium', 'Switzerland']

    enregistrements = []
    debut = datetime(2010, 12, 1)
    fin = datetime(2011, 12, 9)
    intervalle = (fin - debut).days

    # Paires d'articles fréquemment achetés ensemble (patterns réalistes)
    paires_frequentes = [
        ('85123A', '84406B'), ('21730', '22699'), ('71053', '84077'),
        ('23203', '23298'), ('23300', '23323'), ('23301', '23315'),
        ('23327', '23328'), ('23329', '23330'), ('23331', '23332'),
        ('23313', '23310'), ('23322', '23335'), ('23306', '23317'),
        ('23325', '23336'), ('23303', '23304'), ('23338', '23319'),
    ]

    for client_id in customers:
        nb_commandes = max(1, int(np.random.poisson(5)))
        dates_commandes = sorted(
            debut + timedelta(days=np.random.randint(0, intervalle + 1))
            for _ in range(nb_commandes)
        )
        for idx, date_cde in enumerate(dates_commandes):
            facture = f'{536500 + np.random.randint(0, 15000)}'
            nationalite = np.random.choice(pays)
            articles_selectionnes = []

            # 60% de chance d'ajouter une paire fréquente
            if np.random.random() < 0.60:
                paire = paires_frequentes[np.random.randint(0, len(paires_frequentes))]
                articles_selectionnes.extend(paire)

            # Articles supplémentaires aléatoires
            nb_aleatoires = max(0, int(np.random.poisson(1.5)))
            for _ in range(nb_aleatoires):
                article = np.random.choice(codes)
                if article not in articles_selectionnes:
                    articles_selectionnes.append(article)

            for code_article in articles_selectionnes:
                quantite = np.random.randint(1, 8)
                prix_unitaire = prix[code_article]
                enregistrements.append({
                    'InvoiceNo': facture,
                    'StockCode': code_article,
                    'Description': descriptions[code_article],
                    'Quantity': quantite,
                    'InvoiceDate': date_cde,
                    'UnitPrice': prix_unitaire,
                    'CustomerID': client_id,
                    'Country': nationalite
                })

    df = pd.DataFrame(enregistrements)
    print(f"[INFO] Jeu de données généré : {len(df)} transactions, "
          f"{df['CustomerID'].nunique()} clients, "
          f"{df['StockCode'].nunique()} produits distincts")
    return df


# Détection et chargement du fichier source
fichier_csv = "Online_Retail.csv"
fichier_xlsx = "Online_Retail.xlsx"

if os.path.exists(fichier_csv):
    print("[INFO] Chargement du fichier CSV...")
    df = pd.read_csv(fichier_csv, parse_dates=['InvoiceDate'])
elif os.path.exists(fichier_xlsx):
    print("[INFO] Chargement du fichier XLSX...")
    df = pd.read_excel(fichier_xlsx)
else:
    print("[INFO] Aucun fichier source détecté. Génération des données...")
    df = generer_jeu_donnees()

print(f"[INFO] Transactions brutes : {len(df)} lignes")

# =============================================================================
# PHASE 2 : NETTOYAGE ET PRÉTRAITEMENT
# =============================================================================
print("\n[PHASE 2] Nettoyage des données...")

# Suppression des lignes sans identifiant client
avant = len(df)
df = df.dropna(subset=['CustomerID'])
print(f"  - Lignes sans CustomerID supprimées : {avant - len(df)}")

# Filtrage des quantités négatives et annulations (InvoiceNo commençant par C)
df = df[df['Quantity'] > 0]
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

# Création de la colonne de montant total
df['TotalSum'] = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

print(f"  - Transactions valides après nettoyage : {len(df)}")

# =============================================================================
# PHASE 3 : CALCUL DES INDICATEURS RFM
# =============================================================================
print("\n[PHASE 3] Calcul des métriques RFM...")

date_reference = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg(
    Recence=('InvoiceDate', lambda x: (date_reference - x.max()).days),
    Frequence=('InvoiceNo', 'nunique'),
    Montant=('TotalSum', 'sum')
).reset_index()

print(f"  - Clients uniques analysés : {len(rfm)}")
print("\n  Statistiques descriptives RFM :")
print(rfm[['Recence', 'Frequence', 'Montant']].describe().round(2))

# =============================================================================
# PHASE 4 : SEGMENTATION PAR K-MEANS
# =============================================================================
print("\n[PHASE 4] Segmentation par K-Means...")

# Normalisation des features (indispensable pour K-Means)
normalisateur = StandardScaler()
rfm_normalise = normalisateur.fit_transform(
    rfm[['Recence', 'Frequence', 'Montant']]
)

# Méthode du coude pour déterminer le K optimal
inerties = []
bornes_k = range(1, 11)
print("  - Calcul de l'inertie pour K = 1 à 10...")
for k in bornes_k:
    modele = KMeans(n_clusters=k, random_state=42, n_init=10)
    modele.fit(rfm_normalise)
    inerties.append(modele.inertia_)

# Export du graphique Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(bornes_k, inerties, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Nombre de clusters (K)', fontsize=12)
plt.ylabel('Inertie intra-cluster', fontsize=12)
plt.title('Méthode du Coude — Détermination du K optimal', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(bornes_k)
plt.savefig('elbow_method.png', dpi=150, bbox_inches='tight')
plt.close()
print("  - Graphique sauvegardé : elbow_method.png")

# Application du modèle avec K = 4
K = 4
print(f"  - Application de K-Means avec K = {K}...")
modele_kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
rfm['Cluster'] = modele_kmeans.fit_predict(rfm_normalise)

# Cartographie des segments (réordonnancement sémantique basé sur les centroïdes)
centroides = modele_kmeans.cluster_centers_
# On détermine le type de cluster par la récence moyenne (plus bas = plus récent)
ordre_clusters = np.argsort(centroides[:, 0])  # Tri par récence croissante

label_map = {
    ordre_clusters[0]: 'Clients Fidèles (Champions)',
    ordre_clusters[1]: 'Clients Réguliers',
    ordre_clusters[2]: 'Clients Occasionnels',
    ordre_clusters[3]: 'Clients Perdus (Inactifs)'
}
rfm['Segment'] = rfm['Cluster'].map(label_map)

print("\n  Répartition des segments :")
print(rfm['Segment'].value_counts().to_string())

print("\n  Profil moyen par segment :")
profil = rfm.groupby('Segment')[['Recence', 'Frequence', 'Montant']].mean().round(2)
print(profil.to_string())

# =============================================================================
# PHASE 5 : EXPORT DES DONNÉES RFM
# =============================================================================
print("\n[PHASE 5] Export des données RFM segmentées...")
rfm.to_csv('rfm_segments.csv', index=False)
print("  - Fichier exporté : rfm_segments.csv")

# =============================================================================
# PHASE 6 : ANALYSE DU PANIER (MARKET BASKET ANALYSIS)
# =============================================================================
print("\n[PHASE 6] Market Basket Analysis — Algorithme Apriori...")

# Filtrage sur le Royaume-Uni pour homogénéité (90% des données)
df_uk = df[df['Country'] == 'United Kingdom'].copy() if 'Country' in df.columns else df.copy()
print(f"  - Transactions UK conservées : {len(df_uk)}")

# Pivot : matrice binaire (InvoiceNo x Description)
paniers = df_uk.groupby(['InvoiceNo', 'Description'])['Quantity'].sum().unstack().fillna(0)
matrice_binaire = paniers.map(lambda x: 1 if x > 0 else 0)
print(f"  - Matrice générée : {matrice_binaire.shape[0]} paniers x {matrice_binaire.shape[1]} produits")

# Extraction des itemsets fréquents (Apriori)
support_min = 0.008
print(f"  - Support minimum : {support_min}")
itemsets_frequents = apriori(matrice_binaire, min_support=support_min, use_colnames=True)
print(f"  - Itemsets fréquents détectés : {len(itemsets_frequents)}")

# Génération des règles d'association
print("  - Génération des règles (lift > 1.0)...")
regles_export = pd.DataFrame()
if len(itemsets_frequents) > 0:
    regles = association_rules(itemsets_frequents, metric="lift", min_threshold=1.0)
    regles = regles.sort_values('lift', ascending=False)

    # Formatage des colonnes pour l'export
    regles['antecedents'] = regles['antecedents'].apply(lambda x: ', '.join(list(x)))
    regles['consequents'] = regles['consequents'].apply(lambda x: ', '.join(list(x)))

    # Export du tableau final
    colonnes_export = ['antecedents', 'consequents', 'support', 'confidence', 'lift']
    regles_export = regles[colonnes_export].copy()
    regles_export.columns = ['Produit_A_Acheté', 'Produit_B_Recommandé',
                              'Support', 'Confiance', 'Lift']

    regles_export.to_csv('association_rules.csv', index=False)
    print(f"  - Règles d'association exportées : {len(regles_export)}")

    # Top 10 des règles les plus pertinentes
    print("\n  Top 10 des règles (lift le plus élevé) :")
    print("  " + "="*80)
    for i, (_, row) in enumerate(regles_export.head(10).iterrows(), 1):
        print(f"  {i}. SI [{row['Produit_A_Acheté'][:60]}]")
        print(f"     ALORS [{row['Produit_B_Recommandé'][:60]}]")
        print(f"     Support={row['Support']:.4f} | Confiance={row['Confiance']:.4f} | Lift={row['Lift']:.2f}")
        print()
else:
    print("  [AVERTISSEMENT] Aucun itemset fréquent trouvé. Abaisser le support minimum.")
    pd.DataFrame(columns=['Produit_A_Acheté', 'Produit_B_Recommandé',
                           'Support', 'Confiance', 'Lift']).to_csv('association_rules.csv', index=False)

# =============================================================================
# BILAN FINAL
# =============================================================================
print("\n" + "="*60)
print("  BILAN DE L'ANALYSE")
print("="*60)
print(f"  Transactions analysées     : {len(df)}")
print(f"  Clients segmentés           : {len(rfm)}")
print(f"  Segments RFM                : {rfm['Segment'].nunique()}")
print(f"  Règles d'association        : {len(regles_export)}")
print(f"\n  Fichiers générés :")
print(f"    - rfm_segments.csv        (données clients segmentées)")
print(f"    - association_rules.csv   (règles de recommandation)")
print(f"    - elbow_method.png        (graphique du coude)")
print("\n  [SUCCÈS] Pipeline terminé. Prêt pour l'analyse décisionnelle.")
print("="*60)
