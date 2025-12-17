# gui/main_window.py
"""Interface principale de l'application"""

import sys
import numpy as np
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QTableWidget, QTableWidgetItem, QPushButton,
    QLabel, QSpinBox, QDoubleSpinBox, QLineEdit,
    QComboBox, QMessageBox, QProgressBar, QDialog, QFileDialog,
    QGroupBox, QFormLayout, QStatusBar, QToolBar, QHeaderView,
    QCheckBox
)
from PyQt6.QtCore import Qt, pyqtSlot, QTimer
from PyQt6.QtGui import QIcon, QColor, QFont
try:
    from PyQt6.QtChart import QChart, QChartView, QBarSeries, QBarSet, QBarCategoryAxis, QValueAxis
    CHARTS_AVAILABLE = True
except Exception:
    # PyQt6 QtChart may not be installed in all environments; fall back gracefully
    QChart = QChartView = QBarSeries = QBarSet = QBarCategoryAxis = QValueAxis = None
    CHARTS_AVAILABLE = False

from PyQt6.QtGui import QPen, QBrush

import matplotlib.pyplot as plt
try:
    # Matplotlib >= 3.5 unified Qt backend
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
except Exception:
    # Fallback for older environments
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as mpatches

from models.data_manager import DataManager
from models.transport_model import TransportModel
from solvers.worker_thread import SolverThread
import config.settings as settings


class TransportOptimizationGUI(QMainWindow):
    """Application principale d'optimisation de transport"""
    
    def __init__(self):
        super().__init__()
        
        # Initialisation
        self.data_manager = DataManager()
        self.solver_thread = None
        self.current_result = None
        self._updating_ui = False
        # Per-route constraints stored in GUI before sending to worker: {(i,j): (lb, ub)}
        self.route_var_bounds = {}
        
        # Configuration fenêtre
        self.setWindowTitle(f"{settings.APP_NAME} v{settings.APP_VERSION}")
        self.setGeometry(100, 100, settings.WINDOW_WIDTH, settings.WINDOW_HEIGHT)
        self.setStyleSheet(self._get_stylesheet())
        
        # Création de l'interface
        self._create_widgets()
        self._create_toolbar()
        self._create_statusbar()
        
        # Charger les données de test
        self.data_manager.generate_test_data(3, 4)
        self._populate_tables()
    
    def _create_widgets(self):
        """Crée les widgets de l'interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Layout principal
        main_layout = QVBoxLayout(central_widget)
        
        # Onglets
        self.tabs = QTabWidget()
        
        # Onglet 1: Données
        self.tabs.addTab(self._create_data_tab(), "📊 Données")
        
        # Onglet 2: Contraintes avancées
        self.tabs.addTab(self._create_constraints_tab(), "🧩 Contraintes")
        
        # Onglet 3: Résolution
        self.tabs.addTab(self._create_solver_tab(), "⚙️ Résolution")
        
        # Onglet 4: Résultats
        self.tabs.addTab(self._create_results_tab(), "📈 Résultats")
        
        main_layout.addWidget(self.tabs)
        central_widget.setLayout(main_layout)
    
    def _create_data_tab(self):
        """Crée l'onglet de gestion des données"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Groupe: Sources (Usines)
        sources_group = QGroupBox("Sources (Sites de Production)")
        sources_layout = QVBoxLayout()
        
        self.sources_table = QTableWidget()
        self.sources_table.setColumnCount(3)
        self.sources_table.setHorizontalHeaderLabels(["ID", "Nom", "Capacité (tonnes)"])
        self.sources_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.sources_table.itemChanged.connect(self._on_sources_changed)
        sources_layout.addWidget(self.sources_table)
        
        actions_src_layout = QHBoxLayout()
        btn_add_source = QPushButton("➕ Ajouter Source")
        btn_add_source.clicked.connect(self._add_source_row)
        actions_src_layout.addWidget(btn_add_source)
        btn_remove_source = QPushButton("➖ Supprimer sélection")
        btn_remove_source.clicked.connect(self._remove_selected_source)
        actions_src_layout.addWidget(btn_remove_source)
        actions_src_layout.addStretch()
        sources_layout.addLayout(actions_src_layout)
        
        sources_group.setLayout(sources_layout)
        layout.addWidget(sources_group)
        
        # Groupe: Destinations
        dests_group = QGroupBox("Destinations (Centres de Distribution)")
        dests_layout = QVBoxLayout()
        
        self.destinations_table = QTableWidget()
        self.destinations_table.setColumnCount(3)
        self.destinations_table.setHorizontalHeaderLabels(["ID", "Nom", "Demande (tonnes)"])
        self.destinations_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.destinations_table.itemChanged.connect(self._on_destinations_changed)
        dests_layout.addWidget(self.destinations_table)
        
        actions_dst_layout = QHBoxLayout()
        btn_add_dest = QPushButton("➕ Ajouter Destination")
        btn_add_dest.clicked.connect(self._add_destination_row)
        actions_dst_layout.addWidget(btn_add_dest)
        btn_remove_dest = QPushButton("➖ Supprimer sélection")
        btn_remove_dest.clicked.connect(self._remove_selected_destination)
        actions_dst_layout.addWidget(btn_remove_dest)
        actions_dst_layout.addStretch()
        dests_layout.addLayout(actions_dst_layout)
        
        dests_group.setLayout(dests_layout)
        layout.addWidget(dests_group)
        
        # Groupe: Matrice de coûts
        costs_group = QGroupBox(f"Matrice de Coûts de Transport ({settings.COST_UNIT})")
        costs_layout = QVBoxLayout()
        
        self.costs_table = QTableWidget()
        self.costs_table.itemChanged.connect(self._on_cost_changed)
        self._setup_costs_context_menu()
        costs_layout.addWidget(self.costs_table)
        
        # Panneau Contraintes par route
        constraints_group = QGroupBox("Contraintes par Route")
        constraints_layout = QFormLayout()
        self.cb_src = QComboBox()
        self.cb_dst = QComboBox()
        self.spin_min = QDoubleSpinBox(); self.spin_min.setRange(0, 1e12); self.spin_min.setDecimals(2)
        self.spin_max = QDoubleSpinBox(); self.spin_max.setRange(0, 1e12); self.spin_max.setDecimals(2)
        btn_apply = QPushButton("Appliquer")
        btn_clear = QPushButton("Effacer")
        btn_reset_all = QPushButton("Réinitialiser tout")

        btn_apply.clicked.connect(self._apply_route_constraint)
        btn_clear.clicked.connect(self._clear_route_constraint)
        btn_reset_all.clicked.connect(self._reset_all_route_constraints)

        constraints_layout.addRow("Source:", self.cb_src)
        constraints_layout.addRow("Destination:", self.cb_dst)
        constraints_layout.addRow("Min (≥):", self.spin_min)
        constraints_layout.addRow("Max (≤):", self.spin_max)

        row_btns = QHBoxLayout()
        row_btns.addWidget(btn_apply)
        row_btns.addWidget(btn_clear)
        row_btns.addStretch()
        constraints_layout.addRow(row_btns)
        constraints_layout.addRow(btn_reset_all)
        constraints_group.setLayout(constraints_layout)

        costs_group.setLayout(costs_layout)
        layout.addWidget(costs_group)
        layout.addWidget(constraints_group)
        
        # Boutons actions
        actions_layout = QHBoxLayout()
        
        btn_load = QPushButton("📁 Charger JSON")
        btn_load.clicked.connect(self._load_data)
        actions_layout.addWidget(btn_load)
        
        btn_save = QPushButton("💾 Sauvegarder JSON")
        btn_save.clicked.connect(self._save_data)
        actions_layout.addWidget(btn_save)
        
        btn_test = QPushButton("🔄 Données Test")
        btn_test.clicked.connect(self._load_test_data)
        actions_layout.addWidget(btn_test)
        
        layout.addLayout(actions_layout)
        
        widget.setLayout(layout)
        return widget

    def _create_constraints_tab(self):
        """Crée l'onglet des contraintes avancées"""
        widget = QWidget()
        layout = QVBoxLayout()

        # Scénarios de contraintes (permet plusieurs jeux de contraintes)
        scenarios_group = QGroupBox("Scénarios de contraintes")
        sc_layout = QHBoxLayout()
        from PyQt6.QtWidgets import QInputDialog
        self.cb_constraint_sets = QComboBox()
        self.btn_add_constraint_set = QPushButton("Ajouter…")
        self.btn_save_constraint_set = QPushButton("Enregistrer")
        self.btn_delete_constraint_set = QPushButton("Supprimer")

        sc_layout.addWidget(QLabel("Scénario:"))
        sc_layout.addWidget(self.cb_constraint_sets, 1)
        sc_layout.addWidget(self.btn_add_constraint_set)
        sc_layout.addWidget(self.btn_save_constraint_set)
        sc_layout.addWidget(self.btn_delete_constraint_set)
        sc_layout.addStretch()
        scenarios_group.setLayout(sc_layout)
        layout.addWidget(scenarios_group)

        # Store for multiple sets
        if not hasattr(self, '_constraint_sets'):
            self._constraint_sets = {}
        if not hasattr(self, '_current_constraint_set'):
            self._current_constraint_set = "Défaut"
        # Initialize default option if missing
        if "Défaut" not in self._constraint_sets:
            self._constraint_sets["Défaut"] = {}
        self._refresh_constraint_sets_combo()
        self.cb_constraint_sets.currentTextChanged.connect(self._on_constraint_set_changed)
        self.btn_add_constraint_set.clicked.connect(self._on_add_constraint_set)
        self.btn_save_constraint_set.clicked.connect(self._on_save_constraint_set)
        self.btn_delete_constraint_set.clicked.connect(self._on_delete_constraint_set)

        # Global toggles
        global_group = QGroupBox("Global")
        gl = QHBoxLayout()
        self.chk_supply_eq = QCheckBox("Somme sortante par source = Capacité (égalité)")
        self.chk_demand_eq = QCheckBox("Somme entrante par dépôt = Demande (égalité)")
        gl.addWidget(self.chk_supply_eq)
        gl.addWidget(self.chk_demand_eq)
        gl.addStretch()
        global_group.setLayout(gl)
        layout.addWidget(global_group)

        # Supply bounds table
        supply_group = QGroupBox("Bornes totales par Source")
        sv = QVBoxLayout()
        self.supply_bounds_table = QTableWidget()
        self.supply_bounds_table.setColumnCount(3)
        self.supply_bounds_table.setHorizontalHeaderLabels(["Source", "Min (≥)", "Max (≤)"])
        self.supply_bounds_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        sv.addWidget(self.supply_bounds_table)
        supply_group.setLayout(sv)
        layout.addWidget(supply_group)

        # Demand bounds table
        demand_group = QGroupBox("Bornes totales par Destination")
        dv = QVBoxLayout()
        self.demand_bounds_table = QTableWidget()
        self.demand_bounds_table.setColumnCount(3)
        self.demand_bounds_table.setHorizontalHeaderLabels(["Destination", "Min (≥)", "Max (≤)"])
        self.demand_bounds_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        dv.addWidget(self.demand_bounds_table)
        demand_group.setLayout(dv)
        layout.addWidget(demand_group)

        # Apply
        btn_apply = QPushButton("Appliquer aux prochaines résolutions")
        btn_apply.clicked.connect(self._capture_advanced_constraints_from_ui)
        layout.addWidget(btn_apply)

        layout.addStretch()
        widget.setLayout(layout)
        self._populate_advanced_constraints_tables()
    # Apply current scenario (if any data saved)
        self._apply_constraints_set_to_ui(self._current_constraint_set)
        return widget
    
    def _create_solver_tab(self):
        """Crée l'onglet de résolution"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Configuration
        config_group = QGroupBox("Configuration Gurobi")
        config_layout = QFormLayout()
        
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(1, 3600)
        self.timeout_spin.setValue(settings.GUROBI_TIMEOUT)
        self.timeout_spin.setSuffix(" secondes")
        config_layout.addRow("Timeout:", self.timeout_spin)
        
        self.gap_spin = QDoubleSpinBox()
        self.gap_spin.setRange(0, 1)
        self.gap_spin.setSingleStep(0.01)
        self.gap_spin.setValue(settings.GUROBI_MIP_GAP)
        self.gap_spin.setSuffix(" (gap optimal)")
        config_layout.addRow("MIP Gap:", self.gap_spin)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Bouton résoudre
        self.btn_solve = QPushButton("🚀 RÉSOUDRE")
        self.btn_solve.setStyleSheet(f"""
            QPushButton {{
                background-color: {settings.PRIMARY_COLOR};
                color: white;
                padding: 15px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }}
            QPushButton:hover {{
                background-color: #1a6d8a;
            }}
            QPushButton:pressed {{
                background-color: #144d5e;
            }}
        """)
        self.btn_solve.clicked.connect(self._solve)
        layout.addWidget(self.btn_solve)
        
        # Barre de progression
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Info résolution
        self.info_label = QLabel("Prêt à résoudre")
        layout.addWidget(self.info_label)
        
        layout.addStretch()
        widget.setLayout(layout)
        return widget
    
    def _create_results_tab(self):
        """Crée l'onglet des résultats"""
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Valeur optimale
        summary_group = QGroupBox("Résumé Solution")
        summary_layout = QFormLayout()
        
        self.objective_value_label = QLabel("N/A")
        summary_layout.addRow(f"Valeur Optimale ({settings.CURRENCY_SYMBOL}):", self.objective_value_label)
        
        self.status_label = QLabel("N/A")
        summary_layout.addRow("Statut:", self.status_label)
        
        self.time_label = QLabel("N/A")
        summary_layout.addRow("Temps d'exécution (s):", self.time_label)
        
        summary_group.setLayout(summary_layout)
        layout.addWidget(summary_group)
        
        # Matrice de solution
        self.solution_table = QTableWidget()
        self.solution_table.setHorizontalHeaderLabels(["Route", "Quantité Optimale (tonnes)"])
        layout.addWidget(self.solution_table)
        
        # Graphiques
        self.figure = Figure(figsize=(10, 4))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        
        # Bouton export
        btn_export = QPushButton("💾 Exporter Résultats (PNG)")
        btn_export.clicked.connect(self._export_results)
        layout.addWidget(btn_export)
        
        widget.setLayout(layout)
        return widget
    
    def _create_toolbar(self):
        """Crée la barre d'outils"""
        toolbar = QToolBar("Outils Principaux")
        self.addToolBar(toolbar)
        
        toolbar.addAction("📊 Nouvelle Analyse", self._new_analysis)
        toolbar.addSeparator()
        toolbar.addAction("❓ Aide", self._show_help)
        toolbar.addAction("ℹ️ À propos", self._show_about)
    
    def _create_statusbar(self):
        """Crée la barre de statut"""
        self.statusBar().showMessage("Application démarrée")
    
    def _populate_tables(self):
        """Remplit les tables avec les données du gestionnaire"""
        self._updating_ui = True
        # Sources
        self.sources_table.setRowCount(len(self.data_manager.sources))
        for i, source in enumerate(self.data_manager.sources):
            self.sources_table.setItem(i, 0, QTableWidgetItem(source['id']))
            self.sources_table.setItem(i, 1, QTableWidgetItem(source['name']))
            self.sources_table.setItem(i, 2, QTableWidgetItem(f"{source['capacity']:.0f}"))
        
        # Destinations
        self.destinations_table.setRowCount(len(self.data_manager.destinations))
        for j, dest in enumerate(self.data_manager.destinations):
            self.destinations_table.setItem(j, 0, QTableWidgetItem(dest['id']))
            self.destinations_table.setItem(j, 1, QTableWidgetItem(dest['name']))
            self.destinations_table.setItem(j, 2, QTableWidgetItem(f"{dest['demand']:.0f}"))
        
        # Matrice de coûts
        n_sources = len(self.data_manager.sources)
        n_dests = len(self.data_manager.destinations)
        
        headers = [dest['name'] for dest in self.data_manager.destinations]
        self.costs_table.setColumnCount(n_dests)
        self.costs_table.setHorizontalHeaderLabels(headers)
        self.costs_table.setRowCount(n_sources)
        
        for i in range(n_sources):
            source_label = QTableWidgetItem(self.data_manager.sources[i]['name'])
            self.costs_table.setVerticalHeaderItem(i, source_label)
            
            for j in range(n_dests):
                value = self.data_manager.costs[i, j]
                item = QTableWidgetItem(f"{value:.2f}")
                self.costs_table.setItem(i, j, item)
                self._apply_cost_cell_style(i, j)
        # Remplir combos contraintes
        self.cb_src.clear(); self.cb_dst.clear()
        self.cb_src.addItems([s['id'] for s in self.data_manager.sources])
        self.cb_dst.addItems([d['id'] for d in self.data_manager.destinations])
        # Also refresh advanced constraints tables
        self._populate_advanced_constraints_tables()
        self._updating_ui = False
    
    def _add_source_row(self):
        """Ajoute une ligne source"""
        row = self.sources_table.rowCount()
        self.sources_table.insertRow(row)
        self.sources_table.setItem(row, 0, QTableWidgetItem(f"S{row+1}"))
        self.sources_table.setItem(row, 1, QTableWidgetItem("Nouvelle Usine"))
        self.sources_table.setItem(row, 2, QTableWidgetItem("0"))
        self._sync_data_from_tables()
        self._refresh_costs_table_shape()
    
    def _add_destination_row(self):
        """Ajoute une ligne destination"""
        row = self.destinations_table.rowCount()
        self.destinations_table.insertRow(row)
        self.destinations_table.setItem(row, 0, QTableWidgetItem(f"D{row+1}"))
        self.destinations_table.setItem(row, 1, QTableWidgetItem("Nouveau Dépôt"))
        self.destinations_table.setItem(row, 2, QTableWidgetItem("0"))
        self._sync_data_from_tables()
        self._refresh_costs_table_shape()

    def _remove_selected_source(self):
        rows = sorted({i.row() for i in self.sources_table.selectedItems()}, reverse=True)
        if not rows:
            return
        for r in rows:
            self.sources_table.removeRow(r)
        # Constraints depend on indices; clear them on structure change
        self.route_var_bounds.clear()
        self._sync_data_from_tables()
        self._refresh_costs_table_shape()

    def _remove_selected_destination(self):
        rows = sorted({i.row() for i in self.destinations_table.selectedItems()}, reverse=True)
        if not rows:
            return
        for r in rows:
            self.destinations_table.removeRow(r)
        self.route_var_bounds.clear()
        self._sync_data_from_tables()
        self._refresh_costs_table_shape()
    
    def _on_cost_changed(self, item=None):
        """Appelé quand un coût change (met à jour le DataManager)"""
        if self._updating_ui:
            return
        it = item if item is not None else self.costs_table.currentItem()
        if it is None:
            return
        i = it.row()
        j = it.column()
        try:
            val = float(it.text())
        except Exception:
            val = 0.0
            it.setText("0.00")
        if self.data_manager.costs is None:
            return
        if i < self.data_manager.costs.shape[0] and j < self.data_manager.costs.shape[1]:
            self.data_manager.costs[i, j] = val
        self._apply_cost_cell_style(i, j)
    
    def _on_sources_changed(self, item=None):
        if self._updating_ui:
            return
        self._sync_data_from_tables()
    
    def _on_destinations_changed(self, item=None):
        if self._updating_ui:
            return
        self._sync_data_from_tables()
    
    @pyqtSlot()
    def _solve(self):
        """Lance la résolution"""
        # Désactiver le bouton
        self.btn_solve.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Créer le thread de résolution
        self.solver_thread = SolverThread()
        self.solver_thread.finished.connect(self._on_solve_finished)
        self.solver_thread.error.connect(self._on_solve_error)
        self.solver_thread.progress.connect(self._on_solve_progress)
        
        # Configurer le problème
        self._sync_data_from_tables()
        # Appliquer contraintes de routes au thread
        # Nettoyer et pousser les bornes configurées
        if hasattr(self.solver_thread, 'clear_route_constraints'):
            self.solver_thread.clear_route_constraints()
            for (i, j), (lb, ub) in self.route_var_bounds.items():
                if lb is not None and ub is not None and lb == 0.0 and ub == 0.0:
                    self.solver_thread.forbid_route(i, j)
                else:
                    if lb is not None and lb > 0:
                        self.solver_thread.set_route_lower_bound(i, j, lb)
                    if ub is not None:
                        self.solver_thread.set_route_upper_bound(i, j, ub)

        # Advanced constraints (global)
        self._capture_advanced_constraints_from_ui()
        if hasattr(self.solver_thread, 'set_advanced_constraints'):
            self.solver_thread.set_advanced_constraints(
                self._adv_supply_eq, self._adv_demand_eq,
                self._adv_supply_min, self._adv_supply_max,
                self._adv_demand_min, self._adv_demand_max,
            )

        self.solver_thread.set_problem(
            self.data_manager.sources,
            self.data_manager.destinations,
            self.data_manager.costs
        )
        self.solver_thread.set_timeout(self.timeout_spin.value())
        
        # Démarrer
        self.statusBar().showMessage("Résolution en cours...")
        self.solver_thread.start()
    
    @pyqtSlot(object)
    def _on_solve_finished(self, result):
        """Appelé quand la résolution est terminée"""
        self.current_result = result
        
        # Mise à jour de l'onglet résultats
        self.tabs.setCurrentIndex(3)  # Aller à l'onglet résultats (onglet 4)
        
        # Afficher les résultats
        self.objective_value_label.setText(f"{result.optimal_value:.2f} {settings.CURRENCY_SYMBOL}")
        self.status_label.setText(result.status)
        self.time_label.setText(f"{result.execution_time:.2f}")
        
        # Tableau de solutions
        non_zero_flows = [
            (route, qty) for route, qty in result.variables_dict.items()
            if qty > 1e-6
        ]
        
        self.solution_table.setRowCount(len(non_zero_flows))
        self.solution_table.setColumnCount(2)
        self.solution_table.setHorizontalHeaderLabels(["Route", "Quantité (tonnes)"])
        
        for row, (route, qty) in enumerate(non_zero_flows):
            self.solution_table.setItem(row, 0, QTableWidgetItem(route))
            self.solution_table.setItem(row, 1, QTableWidgetItem(f"{qty:.2f}"))
        
        # Graphiques
        self._plot_results(result)
        
        # Messages
        self.progress_bar.setVisible(False)
        self.btn_solve.setEnabled(True)
        self.statusBar().showMessage("✅ Résolution terminée avec succès")
        
        msg = f"""
        Résolution terminée!
        
        Valeur optimale: {result.optimal_value:.2f} {settings.CURRENCY_SYMBOL}
        Statut: {result.status}
        Temps: {result.execution_time:.2f}s
        
        Contraintes satisfaites:
        - Offre: {'✓' if result.constraints_satisfied['supply'] else '✗'}
        - Demande: {'✓' if result.constraints_satisfied['demand'] else '✗'}
        - Non-négativité: {'✓' if result.constraints_satisfied['non_negativity'] else '✗'}
        """
        QMessageBox.information(self, "Résultat", msg)
    
    @pyqtSlot(str)
    def _on_solve_error(self, error_msg):
        """Appelé en cas d'erreur"""
        self.btn_solve.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.statusBar().showMessage(f"❌ Erreur: {error_msg}")
        QMessageBox.critical(self, "Erreur", f"Erreur lors de la résolution:\n{error_msg}")
    
    @pyqtSlot(int)
    def _on_solve_progress(self, value):
        """Miseà jour de la progression"""
        self.progress_bar.setValue(value)
        self.info_label.setText(f"Progression: {value}%")
    
    def _plot_results(self, result):
        """Trace les graphiques de résultats"""
        self.figure.clear()
        
        # Graphique 1: Flux de transport (heatmap)
        ax1 = self.figure.add_subplot(1, 2, 1)
        im = ax1.imshow(result.solution_matrix, cmap='YlOrRd', aspect='auto')
        
        ax1.set_xticks(range(len(self.data_manager.destinations)))
        ax1.set_yticks(range(len(self.data_manager.sources)))
        ax1.set_xticklabels([d['id'] for d in self.data_manager.destinations])
        ax1.set_yticklabels([s['id'] for s in self.data_manager.sources])
        ax1.set_xlabel("Destinations")
        ax1.set_ylabel("Sources")
        ax1.set_title("Matrice de Transport Optimale (tonnes)")
        
        # Ajouter les valeurs
        for i in range(len(self.data_manager.sources)):
            for j in range(len(self.data_manager.destinations)):
                value = result.solution_matrix[i, j]
                if value > 0:
                    ax1.text(j, i, f'{value:.0f}', ha='center', va='center',
                           color='white' if value > result.solution_matrix.max() / 2 else 'black')
        
        self.figure.colorbar(im, ax=ax1, label='Tonnes')
        
        # Graphique 2: Utilisation des capacités
        ax2 = self.figure.add_subplot(1, 2, 2)
        
        sources_used = np.sum(result.solution_matrix, axis=1)
        capacities = self.data_manager.supplies
        
        x = np.arange(len(self.data_manager.sources))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, sources_used, width, label='Utilisé', color=settings.PRIMARY_COLOR)
        bars2 = ax2.bar(x + width/2, capacities, width, label='Capacité', color=settings.WARNING_COLOR)
        
        ax2.set_xlabel('Sources')
        ax2.set_ylabel('Quantité (tonnes)')
        ax2.set_title('Utilisation des Capacités')
        ax2.set_xticks(x)
        ax2.set_xticklabels([s['id'] for s in self.data_manager.sources])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar in bars1:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.0f}', ha='center', va='bottom', fontsize=9)
        
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.0f}', ha='center', va='bottom', fontsize=9)
        
        self.figure.tight_layout()
        self.canvas.draw()

    # ----- Helpers: data sync and costs context menu -----
    def _sync_data_from_tables(self):
        """Reconstruit le DataManager à partir des tables"""
        if self._updating_ui:
            return
        # Sources
        sources = []
        for i in range(self.sources_table.rowCount()):
            sid = self.sources_table.item(i, 0).text() if self.sources_table.item(i, 0) else f"S{i+1}"
            name = self.sources_table.item(i, 1).text() if self.sources_table.item(i, 1) else f"Usine {i+1}"
            try:
                cap = float(self.sources_table.item(i, 2).text()) if self.sources_table.item(i, 2) else 0.0
            except Exception:
                cap = 0.0
                self.sources_table.setItem(i, 2, QTableWidgetItem("0"))
            sources.append({'id': sid, 'name': name, 'capacity': cap})
        # Destinations
        dests = []
        for j in range(self.destinations_table.rowCount()):
            did = self.destinations_table.item(j, 0).text() if self.destinations_table.item(j, 0) else f"D{j+1}"
            name = self.destinations_table.item(j, 1).text() if self.destinations_table.item(j, 1) else f"Dépôt {j+1}"
            try:
                dem = float(self.destinations_table.item(j, 2).text()) if self.destinations_table.item(j, 2) else 0.0
            except Exception:
                dem = 0.0
                self.destinations_table.setItem(j, 2, QTableWidgetItem("0"))
            dests.append({'id': did, 'name': name, 'demand': dem})

        self.data_manager.sources = sources
        self.data_manager.destinations = dests

        # Costs matrix shape
        m, n = len(sources), len(dests)
        if m == 0 or n == 0:
            self.data_manager.costs = np.zeros((m, n))
        else:
            costs = np.zeros((m, n))
            for i in range(m):
                for j in range(n):
                    it = self.costs_table.item(i, j)
                    try:
                        costs[i, j] = float(it.text()) if it else 0.0
                    except Exception:
                        costs[i, j] = 0.0
            self.data_manager.costs = costs

    def _refresh_costs_table_shape(self):
        """Ajuste la forme et les entêtes de la matrice de coûts"""
        self._updating_ui = True
        m = len(self.data_manager.sources)
        n = len(self.data_manager.destinations)
        self.costs_table.clear()
        self.costs_table.setRowCount(m)
        self.costs_table.setColumnCount(n)
        self.costs_table.setHorizontalHeaderLabels([d['name'] for d in self.data_manager.destinations])
        for i in range(m):
            self.costs_table.setVerticalHeaderItem(i, QTableWidgetItem(self.data_manager.sources[i]['name']))
            for j in range(n):
                val = self.data_manager.costs[i, j] if self.data_manager.costs is not None and i < self.data_manager.costs.shape[0] and j < self.data_manager.costs.shape[1] else 0.0
                self.costs_table.setItem(i, j, QTableWidgetItem(f"{val:.2f}"))
                self._apply_cost_cell_style(i, j)
        # Update combos
        self.cb_src.clear(); self.cb_dst.clear()
        self.cb_src.addItems([s['id'] for s in self.data_manager.sources])
        self.cb_dst.addItems([d['id'] for d in self.data_manager.destinations])
        self._populate_advanced_constraints_tables()
        self._updating_ui = False
        # Structure changed -> clear constraints mapping
        self.route_var_bounds.clear()

    def _setup_costs_context_menu(self):
        self.costs_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.costs_table.customContextMenuRequested.connect(self._on_costs_context_menu)

    def _on_costs_context_menu(self, pos):
        idx = self.costs_table.indexAt(pos)
        if not idx.isValid():
            return
        i, j = idx.row(), idx.column()
        from PyQt6.QtWidgets import QMenu, QInputDialog
        menu = QMenu(self)
        act_forbid = menu.addAction("🚫 Interdire la route")
        act_set_max = menu.addAction("📏 Définir un maximum…")
        act_clear = menu.addAction("♻️ Effacer contrainte")
        action = menu.exec(self.costs_table.mapToGlobal(pos))
        if action == act_forbid:
            self.route_var_bounds[(i, j)] = (0.0, 0.0)
            self._apply_cost_cell_style(i, j)
        elif action == act_set_max:
            value, ok = QInputDialog.getDouble(self, "Borne supérieure", "Max (tonnes):", 0.0, 0.0, 1e12, 2)
            if ok:
                self.route_var_bounds[(i, j)] = (0.0, float(value))
                self._apply_cost_cell_style(i, j)
        elif action == act_clear:
            if (i, j) in self.route_var_bounds:
                del self.route_var_bounds[(i, j)]
                self._apply_cost_cell_style(i, j)

    def _apply_cost_cell_style(self, i: int, j: int):
        """Applique un style visuel selon les contraintes de route"""
        item = self.costs_table.item(i, j)
        if item is None:
            return
        # Reset
        item.setToolTip("")
        item.setBackground(QColor("white"))
        key = (i, j)
        if key in self.route_var_bounds:
            lb, ub = self.route_var_bounds[key]
            if lb == 0.0 and ub == 0.0:
                item.setBackground(QColor("#ffd6d6"))  # light red
                item.setToolTip("Route interdite (x=0)")
            elif ub is not None:
                item.setBackground(QColor("#fff2cc"))  # light yellow
                item.setToolTip(f"x ≤ {ub}")

    def _apply_route_constraint(self):
        """Applique une contrainte (min/max) à la route choisie"""
        i = self.cb_src.currentIndex()
        j = self.cb_dst.currentIndex()
        if i < 0 or j < 0:
            return
        lb = max(0.0, float(self.spin_min.value()))
        ub_val = float(self.spin_max.value())
        ub = ub_val if ub_val > 0 else None
        # Si min=0 et max=0 explicitement, considérer comme interdit
        if lb == 0.0 and ub_val == 0.0:
            self.route_var_bounds[(i, j)] = (0.0, 0.0)
        else:
            self.route_var_bounds[(i, j)] = (lb, ub)
        self._apply_cost_cell_style(i, j)

    def _clear_route_constraint(self):
        i = self.cb_src.currentIndex()
        j = self.cb_dst.currentIndex()
        if (i, j) in self.route_var_bounds:
            del self.route_var_bounds[(i, j)]
        self._apply_cost_cell_style(i, j)

    def _reset_all_route_constraints(self):
        self.route_var_bounds.clear()
        # Repeindre la matrice
        for i in range(self.costs_table.rowCount()):
            for j in range(self.costs_table.columnCount()):
                self._apply_cost_cell_style(i, j)
    
    # ----- Advanced constraints helpers -----
    def _populate_advanced_constraints_tables(self):
        if not hasattr(self, 'supply_bounds_table') or not hasattr(self, 'demand_bounds_table'):
            return
        m = len(self.data_manager.sources)
        n = len(self.data_manager.destinations)
        # Supply table
        self.supply_bounds_table.setRowCount(m)
        for i in range(m):
            self.supply_bounds_table.setItem(i, 0, QTableWidgetItem(self.data_manager.sources[i]['id']))
            # default min 0, max = capacity
            self.supply_bounds_table.setItem(i, 1, QTableWidgetItem("0"))
            self.supply_bounds_table.setItem(i, 2, QTableWidgetItem(f"{self.data_manager.sources[i].get('capacity', 0):.0f}"))
        # Demand table
        self.demand_bounds_table.setRowCount(n)
        for j in range(n):
            self.demand_bounds_table.setItem(j, 0, QTableWidgetItem(self.data_manager.destinations[j]['id']))
            # default min = demand, max empty
            self.demand_bounds_table.setItem(j, 1, QTableWidgetItem(f"{self.data_manager.destinations[j].get('demand', 0):.0f}"))
            self.demand_bounds_table.setItem(j, 2, QTableWidgetItem(""))

        # defaults for toggles
        if hasattr(self, 'chk_supply_eq') and hasattr(self, 'chk_demand_eq'):
            self.chk_supply_eq.setChecked(False)
            self.chk_demand_eq.setChecked(False)

        # Try to re-apply current scenario after shape change
        if hasattr(self, '_current_constraint_set'):
            self._apply_constraints_set_to_ui(self._current_constraint_set)

    def _capture_advanced_constraints_from_ui(self):
        # store into transient attrs used for solve
        self._adv_supply_eq = getattr(self, 'chk_supply_eq', None).isChecked() if hasattr(self, 'chk_supply_eq') else False
        self._adv_demand_eq = getattr(self, 'chk_demand_eq', None).isChecked() if hasattr(self, 'chk_demand_eq') else False
        # Read tables to lists with None for empty
        def parse_cell_f(table, r, c):
            it = table.item(r, c)
            if not it:
                return None
            txt = it.text().strip()
            if txt == "":
                return None
            try:
                return float(txt)
            except Exception:
                return None
        if hasattr(self, 'supply_bounds_table'):
            m = self.supply_bounds_table.rowCount()
            self._adv_supply_min = [parse_cell_f(self.supply_bounds_table, i, 1) for i in range(m)]
            self._adv_supply_max = [parse_cell_f(self.supply_bounds_table, i, 2) for i in range(m)]
        else:
            self._adv_supply_min = None
            self._adv_supply_max = None
        if hasattr(self, 'demand_bounds_table'):
            n = self.demand_bounds_table.rowCount()
            self._adv_demand_min = [parse_cell_f(self.demand_bounds_table, j, 1) for j in range(n)]
            self._adv_demand_max = [parse_cell_f(self.demand_bounds_table, j, 2) for j in range(n)]
        else:
            self._adv_demand_min = None
            self._adv_demand_max = None

        # Also return a dict snapshot for scenarios feature
        return {
            'supply_eq': self._adv_supply_eq,
            'demand_eq': self._adv_demand_eq,
            'supply_min': list(self._adv_supply_min) if self._adv_supply_min is not None else None,
            'supply_max': list(self._adv_supply_max) if self._adv_supply_max is not None else None,
            'demand_min': list(self._adv_demand_min) if self._adv_demand_min is not None else None,
            'demand_max': list(self._adv_demand_max) if self._adv_demand_max is not None else None,
        }

    # ----- Scenarios helpers -----
    def _refresh_constraint_sets_combo(self):
        if not hasattr(self, 'cb_constraint_sets'):
            return
        current = getattr(self, '_current_constraint_set', 'Défaut')
        self.cb_constraint_sets.blockSignals(True)
        self.cb_constraint_sets.clear()
        names = sorted(self._constraint_sets.keys()) if hasattr(self, '_constraint_sets') else ["Défaut"]
        for name in names:
            self.cb_constraint_sets.addItem(name)
        # Select current or default
        idx = self.cb_constraint_sets.findText(current)
        self.cb_constraint_sets.setCurrentIndex(idx if idx >= 0 else 0)
        self.cb_constraint_sets.blockSignals(False)

    def _apply_constraints_set_to_ui(self, name: str):
        if not hasattr(self, '_constraint_sets') or name not in self._constraint_sets:
            return
        data = self._constraint_sets[name]
        # Checkboxes
        if hasattr(self, 'chk_supply_eq'):
            self.chk_supply_eq.setChecked(bool(data.get('supply_eq', False)))
        if hasattr(self, 'chk_demand_eq'):
            self.chk_demand_eq.setChecked(bool(data.get('demand_eq', False)))
        # Tables
        def set_table_vals(table, min_list, max_list):
            if table is None:
                return
            rows = table.rowCount()
            for i in range(rows):
                vmin = min_list[i] if (min_list and i < len(min_list)) else None
                vmax = max_list[i] if (max_list and i < len(max_list)) else None
                table.setItem(i, 1, QTableWidgetItem("" if vmin is None else f"{vmin:.0f}"))
                table.setItem(i, 2, QTableWidgetItem("" if vmax is None else f"{vmax:.0f}"))
        set_table_vals(getattr(self, 'supply_bounds_table', None), data.get('supply_min'), data.get('supply_max'))
        set_table_vals(getattr(self, 'demand_bounds_table', None), data.get('demand_min'), data.get('demand_max'))

    def _on_constraint_set_changed(self, name: str):
        if not name:
            return
        self._current_constraint_set = name
        self._apply_constraints_set_to_ui(name)

    def _on_add_constraint_set(self):
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "Nouveau scénario", "Nom du scénario:")
        if not ok or not name.strip():
            return
        name = name.strip()
        # If exists, ask to overwrite? For simplicity, create or replace silently
        snapshot = self._capture_advanced_constraints_from_ui()
        self._constraint_sets[name] = snapshot
        self._current_constraint_set = name
        self._refresh_constraint_sets_combo()
        self._apply_constraints_set_to_ui(name)

    def _on_save_constraint_set(self):
        name = getattr(self, '_current_constraint_set', 'Défaut')
        snapshot = self._capture_advanced_constraints_from_ui()
        self._constraint_sets[name] = snapshot
        self.statusBar().showMessage(f"Scénario '{name}' enregistré", 3000)

    def _on_delete_constraint_set(self):
        name = getattr(self, '_current_constraint_set', 'Défaut')
        if name == 'Défaut':
            QMessageBox.warning(self, "Information", "Le scénario 'Défaut' ne peut pas être supprimé.")
            return
        if name in self._constraint_sets:
            del self._constraint_sets[name]
        self._current_constraint_set = 'Défaut'
        self._refresh_constraint_sets_combo()
        self._apply_constraints_set_to_ui('Défaut')
    
    def _load_data(self):
        """Charge les données depuis un fichier"""
        filename, _ = QFileDialog.getOpenFileName(self, "Charger Données", "", "JSON Files (*.json)")
        if filename:
            if self.data_manager.load_from_json(filename):
                self._populate_tables()
                QMessageBox.information(self, "Succès", "Données chargées avec succès")
            else:
                QMessageBox.critical(self, "Erreur", "Erreur lors du chargement des données")
    
    def _save_data(self):
        """Sauvegarde les données"""
        filename, _ = QFileDialog.getSaveFileName(self, "Sauvegarder Données", "", "JSON Files (*.json)")
        if filename:
            if self.data_manager.save_to_json(filename):
                QMessageBox.information(self, "Succès", "Données sauvegardées avec succès")
            else:
                QMessageBox.critical(self, "Erreur", "Erreur lors de la sauvegarde")
    
    def _load_test_data(self):
        """Charge des données de test"""
        self.data_manager.generate_test_data(3, 4)
        self._populate_tables()
        QMessageBox.information(self, "Test", "Données de test chargées")
    
    def _export_results(self):
        """Exporte les résultats"""
        if self.current_result is None:
            QMessageBox.warning(self, "Avertissement", "Aucun résultat à exporter")
            return
        
        filename, _ = QFileDialog.getSaveFileName(self, "Exporter Résultats", "", "PNG Files (*.png)")
        if filename:
            self.figure.savefig(filename, dpi=300, bbox_inches='tight')
            QMessageBox.information(self, "Succès", f"Résultats exportés vers {filename}")
    
    def _new_analysis(self):
        """Nouvelle analyse"""
        self.tabs.setCurrentIndex(0)
    
    def _show_help(self):
        """Affiche l'aide"""
        msg = """
        APPLICATION DE TRANSPORT - AIDE
        =================================
        
        1. Onglet DONNÉES:
           - Entrez les sources (sites de production)
           - Entrez les destinations (centres de distribution)
           - Remplissez la matrice de coûts de transport
        
        2. Onglet RÉSOLUTION:
           - Configurez les paramètres Gurobi
           - Cliquez sur RÉSOUDRE pour lancer l'optimisation
        
        3. Onglet RÉSULTATS:
           - Visualisez la solution optimale
           - Consultez les flux de transport
           - Exportez les graphiques
        
        Le problème minimize:
            Z = Σ Σ c[i,j] * x[i,j]
        
        Sous les contraintes:
            Σ_j x[i,j] ≤ supply[i]     (capacité)
            Σ_i x[i,j] ≥ demand[j]     (demande)
            x[i,j] ≥ 0                   (non-négativité)
        """
        QMessageBox.information(self, "Aide", msg)
    
    def _show_about(self):
        """Affiche À propos"""
        msg = f"""
        {settings.APP_NAME}
        Version: {settings.APP_VERSION}
        
        Application d'optimisation du transport
        Transfert de matières premières entre sites
        
        Technologie:
        - Python + PyQt6
        - Gurobi Optimizer
        - Programmation Linéaire (PL)
        
        © 2024 - Projet Recherche Opérationnelle
        """
        QMessageBox.information(self, "À propos", msg)
    
    def _get_stylesheet(self):
        """Retourne les styles CSS"""
        return f"""
        QMainWindow {{
            background-color: {settings.BACKGROUND_COLOR};
        }}
        QGroupBox {{
            border: 2px solid {settings.PRIMARY_COLOR};
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px 0 5px;
        }}
        QPushButton {{
            background-color: {settings.PRIMARY_COLOR};
            color: white;
            border: none;
            padding: 8px;
            border-radius: 4px;
            font-weight: bold;
        }}
        QPushButton:hover {{
            background-color: #1a6d8a;
        }}
        QPushButton:pressed {{
            background-color: #0f4a5c;
        }}
        QTabWidget::pane {{
            border: 1px solid #c7c7c7;
            border-radius: 4px;
            padding: 4px;
        }}
        QTabBar::tab {{
            background: #ffffff;
            border: 1px solid #c7c7c7;
            padding: 6px 10px;
            margin-right: 2px;
        }}
        QTabBar::tab:selected {{
            background: #eef9fc;
            color: #0b556a;
            font-weight: bold;
        }}
        QTableWidget {{
            gridline-color: #cccccc;
            alternate-background-color: #f9f9f9;
            selection-background-color: #d0eef7;
            selection-color: #00323f;
        }}
        QHeaderView::section {{
            background-color: {settings.PRIMARY_COLOR};
            color: white;
            padding: 5px;
            border: 1px solid #cccccc;
        }}
        QProgressBar {{
            border: 2px solid {settings.PRIMARY_COLOR};
            border-radius: 5px;
            text-align: center;
        }}
        QProgressBar::chunk {{
            background-color: {settings.SUCCESS_COLOR};
        }}
        """

    def closeEvent(self, event):
        """Ensure worker thread stops cleanly when window closes."""
        try:
            if hasattr(self, 'solver_thread') and self.solver_thread is not None:
                if self.solver_thread.isRunning():
                    self.solver_thread.quit()
                    self.solver_thread.wait(2000)
        except Exception:
            pass
        super().closeEvent(event)


def main():
    """Point d'entrée de l'application"""
    app = __import__('PyQt6.QtWidgets', fromlist=['QApplication']).QApplication(sys.argv)
    window = TransportOptimizationGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
