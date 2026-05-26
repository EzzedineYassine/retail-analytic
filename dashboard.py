# -*- coding: utf-8 -*-
"""
Interface décisionnelle — Analyse Retail
Auteurs : Yassine Ezzedine & Chahin Lahirech - FSEGN
Module : Visualisation interactive des segments RFM et règles d'association
"""

import sys, os, pandas as pd, numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QColor, QPalette
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Palette de couleurs professionnelle
COULEURS = {
    'fond': '#1e1e2e',
    'carte': '#2b2b3d',
    'texte': '#ffffff',
    'primaire': '#6366f1',
    'secondaire': '#06b6d4',
    'succes': '#059669',
    'danger': '#dc2626',
    'avertissement': '#d97706',
    'kpi1': '#7c3aed',
    'kpi2': '#0891b2',
    'kpi3': '#059669',
    'kpi4': '#d97706',
}

PALETTE_SEGMENTS = {
    'Clients Fidèles (Champions)': '#f59e0b',
    'Clients Réguliers': '#10b981',
    'Clients Occasionnels': '#3b82f6',
    'Clients Perdus (Inactifs)': '#ef4444',
}

plt.style.use('dark_background')


class CarteKPI(QFrame):
    """Widget de carte KPI stylisée."""
    def __init__(self, titre, valeur, couleur):
        super().__init__()
        self.setMinimumWidth(200)
        self.setFixedHeight(110)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {couleur};
                border-radius: 10px;
            }}
        """)
        layout = QVBoxLayout()
        layout.setContentsMargins(15, 8, 15, 8)
        lbl_titre = QLabel(titre)
        lbl_titre.setFont(QFont("Segoe UI", 9))
        lbl_titre.setStyleSheet("color: rgba(255,255,255,0.9);")
        lbl_titre.setAlignment(Qt.AlignCenter)
        lbl_val = QLabel(str(valeur))
        lbl_val.setFont(QFont("Segoe UI", 24, QFont.Bold))
        lbl_val.setStyleSheet("color: white;")
        lbl_val.setAlignment(Qt.AlignCenter)
        layout.addWidget(lbl_titre)
        layout.addWidget(lbl_val)
        self.setLayout(layout)


class GraphiqueCanvas(FigureCanvas):
    """Canvas matplotlib intégré à PyQt."""
    def __init__(self, figure=None):
        if figure is None:
            self.figure = Figure(figsize=(10, 4), facecolor='#1e1e2e')
        else:
            self.figure = figure
        super().__init__(self.figure)
        self.figure.tight_layout()


class ApplicationAnalyse(QMainWindow):
    """Interface principale de l'application décisionnelle."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Analyse décisionnelle — Segmentation & Recommandations")
        self.setGeometry(100, 50, 1300, 800)
        self.donnees_chargees = False
        self.charger_donnees()
        self.initialiser_interface()

    def charger_donnees(self):
        """Chargement des fichiers produits par le pipeline."""
        try:
            chemin_dossier = os.path.dirname(os.path.abspath(__file__))
            self.rfm = pd.read_csv(os.path.join(chemin_dossier, "rfm_segments.csv"))

            chemin_retail = os.path.join(chemin_dossier, "Online_Retail.csv")
            if os.path.exists(chemin_retail):
                self.df_ventes = pd.read_csv(chemin_retail, parse_dates=['InvoiceDate'])
            else:
                self.df_ventes = None

            chemin_regles = os.path.join(chemin_dossier, "association_rules.csv")
            self.regles = pd.read_csv(chemin_regles)

            self.donnees_chargees = True
            print(f"[OK] Données chargées : {len(self.rfm)} clients, "
                  f"{len(self.regles)} règles, "
                  f"{'avec' if self.df_ventes is not None else 'sans'} historique ventes")

        except Exception as e:
            QMessageBox.critical(self, "Erreur de chargement",
                                 f"Impossible de charger les données :\n{e}\n\n"
                                 "Veuillez exécuter rfm_analysis.py d'abord.")
            sys.exit(1)

    def initialiser_interface(self):
        """Construction de l'interface à onglets."""
        onglets = QTabWidget()
        onglets.setStyleSheet("""
            QTabWidget::pane { background-color: #1e1e2e; border: none; }
            QTabBar::tab {
                background-color: #2b2b3d; color: white;
                padding: 10px 25px; margin-right: 3px;
                border-top-left-radius: 8px; border-top-right-radius: 8px;
                font-size: 12px; font-weight: bold;
            }
            QTabBar::tab:selected { background-color: #7c3aed; }
        """)
        onglets.addTab(self.construire_vue_ensemble(), "Vue d'ensemble")
        onglets.addTab(self.construire_vue_rfm(), "Segmentation RFM")
        onglets.addTab(self.construire_vue_croisee(), "Recommandations Cross-Selling")
        self.setCentralWidget(onglets)

    # ======================================================================
    # ONGLET 1 : VUE D'ENSEMBLE
    # ======================================================================
    def construire_vue_ensemble(self):
        onglet = QWidget()
        onglet.setStyleSheet(f"background-color: {COULEURS['fond']};")
        layout = QVBoxLayout()

        # ── Indicateurs clés de performance ──
        ca_total = self.rfm['Montant'].sum()
        nb_clients = len(self.rfm)
        nb_commandes = self.rfm['Frequence'].sum()
        panier_moyen = ca_total / nb_commandes if nb_commandes > 0 else 0
        freq_moyenne = self.rfm['Frequence'].mean()

        grille_kpi = QHBoxLayout()
        grille_kpi.setSpacing(12)
        indicateurs = [
            ("Chiffre d'affaires", f"{ca_total:,.0f} EUR", COULEURS['kpi1']),
            ("Clients actifs", f"{nb_clients}", COULEURS['kpi2']),
            ("Panier moyen", f"{panier_moyen:.2f} EUR", COULEURS['kpi3']),
            ("Freq. moyenne", f"{freq_moyenne:.1f} cmd", COULEURS['kpi4']),
        ]
        for titre, valeur, couleur in indicateurs:
            grille_kpi.addWidget(CarteKPI(titre, valeur, couleur))
        layout.addLayout(grille_kpi)

        titre_graph = QLabel("Chiffre d'affaires mensuel")
        titre_graph.setStyleSheet("color: white; font-size: 12px; font-weight: bold; padding: 8px 0 4px 0;")
        layout.addWidget(titre_graph)
        layout.addWidget(self.generer_graphique_ca_mensuel())
        onglet.setLayout(layout)
        return onglet

    def generer_graphique_ca_mensuel(self):
        fig = Figure(figsize=(11, 4), facecolor='#1e1e2e')
        ax = fig.add_subplot(111, facecolor='#2b2b3d')

        if self.df_ventes is not None and 'TotalSum' in self.df_ventes.columns:
            df_temp = self.df_ventes.copy()
            df_temp['Mois'] = df_temp['InvoiceDate'].dt.to_period('M')
            ventes_mensuelles = df_temp.groupby('Mois')['TotalSum'].sum()
            x_pos = range(len(ventes_mensuelles))
            ax.plot(x_pos, ventes_mensuelles.values,
                    color='#7c3aed', linewidth=2.5, marker='o', markersize=6)
            ax.fill_between(x_pos, ventes_mensuelles.values, alpha=0.15, color='#7c3aed')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(ventes_mensuelles.index.astype(str), rotation=45, ha='right', fontsize=8)
        else:
            # Utiliser les données RFM comme approximation
            ax.text(0.5, 0.5, "Données mensuelles indisponibles\n"
                              "Ajouter Online_Retail.csv pour l'analyse temporelle",
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=12, color='#94a3b8')

        ax.set_title("Chiffre d'affaires mensuel", fontsize=14, fontweight='bold', color='white')
        ax.set_ylabel("Revenu (€)", fontsize=11, color='white')
        ax.tick_params(colors='white', labelsize=9)
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        return GraphiqueCanvas(fig)

    # ======================================================================
    # ONGLET 2 : SEGMENTATION RFM
    # ======================================================================
    def construire_vue_rfm(self):
        onglet = QWidget()
        onglet.setStyleSheet(f"background-color: {COULEURS['fond']};")
        layout = QVBoxLayout()

        # ── Titre ──
        titre = QLabel("Analyse de la segmentation client (RFM + K-Means)")
        titre.setFont(QFont("Segoe UI", 13, QFont.Bold))
        titre.setStyleSheet("color: white; padding: 8px 0;")
        layout.addWidget(titre)

        # ── Graphique : Nuage de points Fréquence vs Montant ──
        layout.addWidget(self.generer_scatter_rfm())

        # ── Graphique : Répartition du CA par segment ──
        layout.addWidget(self.generer_barres_segment())

        onglet.setLayout(layout)
        return onglet

    def generer_scatter_rfm(self):
        fig = Figure(figsize=(11, 5), facecolor='#1e1e2e')
        ax = fig.add_subplot(111, facecolor='#2b2b3d')

        for segment in self.rfm['Segment'].unique():
            sous_ensemble = self.rfm[self.rfm['Segment'] == segment]
            couleur = PALETTE_SEGMENTS.get(segment, '#94a3b8')
            ax.scatter(sous_ensemble['Frequence'], sous_ensemble['Montant'],
                       c=couleur, label=segment, alpha=0.7, s=50,
                       edgecolors='white', linewidth=0.5)

        ax.set_xlabel("Fréquence d'achat", fontsize=11, color='white')
        ax.set_ylabel("Montant total dépensé (€)", fontsize=11, color='white')
        ax.set_title("Cartographie des segments — Fréquence vs Montant",
                     fontsize=13, fontweight='bold', color='white')
        ax.legend(facecolor='#1e1e2e', edgecolor='none', labelcolor='white', fontsize=9)
        ax.tick_params(colors='white', labelsize=9)
        ax.grid(True, alpha=0.12)
        fig.tight_layout()
        return GraphiqueCanvas(fig)

    def generer_barres_segment(self):
        fig = Figure(figsize=(11, 3.2), facecolor='#1e1e2e')
        ax = fig.add_subplot(111, facecolor='#2b2b3d')

        ca_par_segment = self.rfm.groupby('Segment')['Montant'].sum().sort_values(ascending=False)
        couleurs_barres = [PALETTE_SEGMENTS.get(s, '#94a3b8') for s in ca_par_segment.index]
        barres = ax.bar(ca_par_segment.index, ca_par_segment.values,
                        color=couleurs_barres, edgecolor='white', linewidth=0.8)

        for barre in barres:
            hauteur = barre.get_height()
            ax.text(barre.get_x() + barre.get_width() / 2., hauteur + 200,
                    f"{hauteur:,.0f} €\n({hauteur / ca_par_segment.sum() * 100:.1f}%)",
                    ha='center', va='bottom', fontsize=9, color='white', fontweight='bold')

        ax.set_title("Répartition du chiffre d'affaires par segment",
                     fontsize=13, fontweight='bold', color='white')
        ax.set_ylabel("Chiffre d'affaires (€)", fontsize=11, color='white')
        ax.tick_params(colors='white', labelsize=9)
        ax.set_xticklabels(ca_par_segment.index, fontsize=8)
        ax.grid(True, alpha=0.12, axis='y')
        fig.tight_layout()
        return GraphiqueCanvas(fig)

    # ======================================================================
    # ONGLET 3 : RECOMMANDATIONS CROSS-SELLING
    # ======================================================================
    def construire_vue_croisee(self):
        onglet = QWidget()
        onglet.setStyleSheet(f"background-color: {COULEURS['fond']};")
        layout = QVBoxLayout()

        # ── Barre de filtres ──
        cadre_filtres = QFrame()
        cadre_filtres.setStyleSheet(f"background-color: {COULEURS['carte']}; border-radius: 8px; padding: 10px;")
        grille_filtres = QHBoxLayout()
        grille_filtres.setContentsMargins(5, 2, 5, 2)

        lbl_rech = QLabel("Rechercher un produit :")
        lbl_rech.setStyleSheet("color: white; font-size: 11px;")
        grille_filtres.addWidget(lbl_rech)
        self.champ_recherche = QLineEdit()
        self.champ_recherche.setPlaceholderText("Saisir un nom de produit...")
        self.champ_recherche.setStyleSheet("""
            QLineEdit {
                background-color: #1e1e2e; color: white; border: 1px solid #7c3aed;
                border-radius: 6px; padding: 6px 12px; font-size: 12px;
            }
        """)
        self.champ_recherche.textChanged.connect(self.actualiser_tableau_regles)
        grille_filtres.addWidget(self.champ_recherche)

        lbl_lift = QLabel("  Lift minimum :")
        lbl_lift.setStyleSheet("color: white; font-size: 11px;")
        grille_filtres.addWidget(lbl_lift)
        self.spin_lift = QDoubleSpinBox()
        self.spin_lift.setRange(1.0, 100.0)
        self.spin_lift.setValue(1.5)
        self.spin_lift.setSingleStep(0.5)
        self.spin_lift.setStyleSheet("""
            QDoubleSpinBox {
                background-color: #1e1e2e; color: white; border: 1px solid #7c3aed;
                border-radius: 6px; padding: 6px; font-size: 12px;
            }
        """)
        self.spin_lift.valueChanged.connect(self.actualiser_tableau_regles)
        grille_filtres.addWidget(self.spin_lift)

        self.label_compteur = QLabel("")
        self.label_compteur.setStyleSheet("color: #94a3b8; font-size: 11px;")
        grille_filtres.addWidget(self.label_compteur)
        grille_filtres.addStretch()
        cadre_filtres.setLayout(grille_filtres)
        layout.addWidget(cadre_filtres)

        # ── Tableau des règles ──
        self.tableau_regles = QTableWidget()
        self.tableau_regles.setAlternatingRowColors(True)
        self.tableau_regles.setSortingEnabled(True)
        self.tableau_regles.setStyleSheet("""
            QTableWidget {
                background-color: #2b2b3d; color: white; gridline-color: #3b3b5c;
                border-radius: 8px; font-size: 11px;
            }
            QHeaderView::section {
                background-color: #7c3aed; color: white; padding: 8px;
                font-weight: bold; font-size: 11px; border: none;
            }
            QTableWidget::item:alternate { background-color: #33334d; }
        """)
        self.actualiser_tableau_regles()
        layout.addWidget(self.tableau_regles)

        # ── Légende ──
        legende = QLabel(
            "Support = frequence de la regle dans les transactions  |  "
            "Confiance = probabilite que B suit A  |  "
            "Lift > 1 = correlation positive entre A et B"
        )
        legende.setStyleSheet("color: #94a3b8; font-size: 10px; padding: 8px 4px;")
        layout.addWidget(legende)

        onglet.setLayout(layout)
        return onglet

    def actualiser_tableau_regles(self):
        """Filtre et affiche les règles selon les critères de recherche."""
        texte = self.champ_recherche.text().strip().lower()
        lift_min = self.spin_lift.value()

        # Application des filtres
        filtrees = self.regles[self.regles['Lift'] >= lift_min].copy()

        if texte:
            masque = (
                filtrees['Produit_A_Acheté'].str.lower().str.contains(texte, na=False) |
                filtrees['Produit_B_Recommandé'].str.lower().str.contains(texte, na=False)
            )
            filtrees = filtrees[masque]

        # Limitation pour les performances
        nb_resultats = min(len(filtrees), 1000)
        filtrees = filtrees.head(nb_resultats)

        self.label_compteur.setText(f"  {nb_resultats} règle(s) trouvée(s)")

        # Remplissage du tableau
        self.tableau_regles.setColumnCount(5)
        entetes = ["Produit acheté (A)", "Produit recommandé (B)",
                    "Support", "Confiance", "Lift"]
        self.tableau_regles.setHorizontalHeaderLabels(entetes)
        self.tableau_regles.setRowCount(nb_resultats)

        for i in range(nb_resultats):
            row = filtrees.iloc[i]
            self.tableau_regles.setItem(i, 0, QTableWidgetItem(str(row['Produit_A_Acheté'])[:100]))
            self.tableau_regles.setItem(i, 1, QTableWidgetItem(str(row['Produit_B_Recommandé'])[:100]))
            self.tableau_regles.setItem(i, 2, QTableWidgetItem(f"{row['Support']:.4f}"))
            self.tableau_regles.setItem(i, 3, QTableWidgetItem(f"{row['Confiance']:.4f}"))

            item_lift = QTableWidgetItem(f"{row['Lift']:.2f}")
            if row['Lift'] >= 3:
                item_lift.setForeground(QColor('#10b981'))  # Vert = forte corrélation
            elif row['Lift'] >= 2:
                item_lift.setForeground(QColor('#f59e0b'))  # Orange = corrélation modérée
            self.tableau_regles.setItem(i, 4, item_lift)

        self.tableau_regles.resizeColumnsToContents()
        header = self.tableau_regles.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Stretch)


# ======================================================================
# POINT D'ENTRÉE
# ======================================================================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Thème sombre global
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor('#1e1e2e'))
    palette.setColor(QPalette.WindowText, QColor('#ffffff'))
    palette.setColor(QPalette.Base, QColor('#2b2b3d'))
    app.setPalette(palette)

    fenetre = ApplicationAnalyse()
    fenetre.show()
    sys.exit(app.exec_())
