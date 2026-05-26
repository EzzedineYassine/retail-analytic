# Projet d'Analyse Décisionnelle — Segmentation Client & Market Basket Analysis

**Auteurs : Yassine Ezzedine & Chahin Lahirech**  
**Établissement : FSEGN (Faculté des Sciences Économiques et de Gestion de Nantes)**  
**Contexte : Projet académique — BI et Data Mining**  
**Technologies : Python 3.12, Scikit-Learn, MLxtend, PyQt5, Pandas, Matplotlib**

---

## Présentation du projet

Ce projet met en œuvre une chaîne complète d'analyse de données retail, allant du traitement des transactions brutes jusqu'à la visualisation décisionnelle dans une interface graphique. L'objectif est double :

1. **Segmentation de la clientèle** par la méthode RFM (Récence, Fréquence, Montant) couplée à un clustering K-Means, afin d'identifier les profils comportementaux et d'adapter la stratégie marketing.
2. **Analyse du panier d'achat** via l'algorithme Apriori, permettant d'extraire des règles d'association entre produits pour alimenter des stratégies de cross-selling et de recommandation.

L'interface de restitution, développée avec PyQt5, offre un tableau de bord interactif destiné à un responsable marketing ou un analyste métier.

---

## Architecture du pipeline

```
Transactions brutes (CSV/XLSX)
        │
        ▼
┌─────────────────────────────┐
│  Phase 1 : Nettoyage        │
│  - Suppression des NULL     │
│  - Filtrage des annulations │
│  - Calcul du montant total  │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Phase 2 : RFM              │
│  - Récence (R)              │
│  - Fréquence (F)            │
│  - Montant (M)              │
└─────────────────────────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
┌──────────────────────┐   ┌──────────────────────────┐
│  Phase 3 : K-Means   │   │  Phase 5 : Apriori        │
│  - Normalisation     │   │  - Matrice binaire        │
│  - Elbow Method      │   │  - Itemsets fréquents     │
│  - Segmentation (K=4)│   │  - Règles (lift > 1.0)    │
└──────────────────────┘   └──────────────────────────┘
        │                              │
        ▼                              ▼
┌──────────────────────┐   ┌──────────────────────────┐
│  rfm_segments.csv    │   │  association_rules.csv   │
└──────────────────────┘   └──────────────────────────┘
        │                              │
        └──────────────┬───────────────┘
                       ▼
          ┌─────────────────────┐
          │  Dashboard PyQt5    │
          │  (3 onglets)        │
          └─────────────────────┘
```

---

## Structure du dépôt

| Fichier | Description |
|---|---|
| `rfm_analysis.py` | Pipeline principal : nettoyage, RFM, K-Means, Apriori, export CSV |
| `dashboard.py` | Interface utilisateur PyQt5 : visualisation et filtres interactifs |
| `rfm_segments.csv` | Export : indicateurs RFM + affectation des clusters par client |
| `association_rules.csv` | Export : règles d'association (support, confiance, lift) |
| `elbow_method.png` | Diagnostic : courbe d'inertie pour la détermination du K optimal |
| `README.md` | Documentation du projet |

---

## Prérequis et installation

### Environnement requis

- **Python 3.10+**
- Librairies : `pandas`, `numpy`, `scikit-learn`, `mlxtend`, `matplotlib`, `PyQt5`, `openpyxl`

### Installation rapide

```bash
pip install pandas numpy scikit-learn mlxtend matplotlib PyQt5 openpyxl
```

### Jeu de données

Le pipeline accepte deux formats d'entrée :
- **Online_Retail.csv** (CSV avec colonne `InvoiceDate` en timestamp)
- **Online_Retail.xlsx** (fichier Excel natif)

En l'absence de fichier source, un générateur synthétique produit automatiquement ~6 500 transactions réparties sur 470 clients et 50 produits référencés. Ce jeu de données est structuré pour reproduire les caractéristiques statistiques du dataset UCI "Online Retail" (n°352).

---

## Utilisation

### 1. Exécution du pipeline d'analyse

```bash
python rfm_analysis.py
```

Ce script enchaîne les phases suivantes :
- Chargement et validation des données sources
- Nettoyage (filtrage des annulations, suppression des valeurs manquantes)
- Agrégation RFM par identifiant client
- Normalisation centrée-réduite (StandardScaler)
- Recherche du K optimal par la méthode du coude (Elbow Method)
- Clustering K-Means avec K=4
- Cartographie sémantique des clusters (Champions, Réguliers, Occasionnels, Perdus)
- Pivotement des transactions en matrice binaire
- Extraction des itemsets fréquents par Apriori
- Génération des règles d'association avec filtrage lift > 1.0
- Export des fichiers CSV pour l'analyse décisionnelle

### 2. Lancement du tableau de bord

```bash
python dashboard.py
```

L'interface graphique se compose de trois onglets décisionnels.

---

## Structure de l'interface décisionnelle

### Onglet 1 : Vue d'ensemble

Quatre indicateurs clés de performance (KPI) :
- **Chiffre d'affaires total** cumulé sur la période d'analyse
- **Nombre de clients actifs** dans la base
- **Panier moyen** (CA total / nombre de commandes)
- **Fréquence moyenne** (commandes par client)

Un graphique d'évolution mensuelle permet de visualiser la saisonnalité des ventes.

### Onglet 2 : Segmentation RFM

Deux visualisations complémentaires :

1. **Nuage de points Fréquence × Montant** — Chaque point représente un client. La couleur du point est déterminée par son segment d'appartenance (Champions, Réguliers, Occasionnels, Perdus). Ce graphique permet d'appréhender visuellement la répartition des clusters dans l'espace RFM.

2. **Diagramme en barres du chiffre d'affaires par segment** — Affiche la contribution de chaque segment au CA total, avec le pourcentage associé. Permet d'identifier immédiatement les groupes à forte valeur ajoutée.

### Onglet 3 : Recommandations Cross-Selling

Un tableau dynamique des règles d'association, avec :
- **Barre de recherche textuelle** : filtrer par nom de produit (colonne A ou B)
- **Seuil de Lift ajustable** : curseur pour définir le minimum de corrélation
- **Compteur de résultats** : nombre de règles correspondant aux critères

Chaque ligne présente une règle sous la forme **SI [produit A] ALORS [produit B]**, accompagnée des métriques :
- **Support** : proportion de transactions contenant A et B simultanément
- **Confiance** : probabilité conditionnelle P(B|A)
- **Lift** : rapport de vraisemblance (indépendance vs corrélation)

Un code couleur (vert/orange) signale visuellement la force de l'association.

---

## Métriques et définitions

### RFM (Récence, Fréquence, Montant)

| Métrique | Définition | Unité |
|---|---|---|
| Récence | Nombre de jours depuis la dernière commande | Jours |
| Fréquence | Nombre de commandes uniques | Unité |
| Montant | Somme totale dépensée | Euros |

### Indicateurs d'association

| Métrique | Formule | Interprétation |
|---|---|---|
| Support | P(A ∩ B) | Popularité de la combinaison |
| Confiance | P(B \| A) = P(A ∩ B) / P(A) | Fiabilité de la règle |
| Lift | P(A ∩ B) / (P(A) × P(B)) | Lift > 1 : corrélation positive |

### Segmentation par K-Means

L'algorithme K-Means partitionne les clients en K groupes en minimisant la somme des distances intra-cluster (inertie). La normalisation des variables par StandardScaler est indispensable pour éviter qu'une variable (ex : Montant) ne domine les autres dans le calcul des distances euclidiennes.

Les segments obtenus sont réordonnés sémantiquement selon la récence moyenne, du plus actif (Champions) au moins actif (Perdus).

---

## Notes techniques

- Le générateur de données synthétiques intègre des paires d'achats fréquents (15 combinaisons) pour assurer la production de règles d'association exploitables. En environnement réel, ces règles émergent naturellement des données.
- La matrice binaire pour Apriori est construite au niveau du panier (InvoiceNo) et non de la ligne de transaction, afin de représenter la composition des achats.
- Le seuil de support pour Apriori est fixé à 0.8% (0.008), adapté à la taille du jeu de données. Pour un jeu de production de plusieurs centaines de milliers de transactions, un seuil de 1 à 2% est recommandé.
- L'interface PyQt5 utilise le thème sombre (dark mode) pour le confort visuel, avec une palette de couleurs adaptée à l'affichage de données.
