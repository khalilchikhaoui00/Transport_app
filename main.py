# main.py
"""
APPLICATION D'OPTIMISATION DE TRANSPORT
Problème de Transport - Programmation Linéaire
Contexte: Approvisionnement - Transfert de matières premières entre sites de production

Structure de l'application:
- models/: Modèles mathématiques et gestion des données
- gui/: Interface graphique PyQt6
- solvers/: Intégration Gurobi et threads de résolution
- visualization/: Graphiques et visualisations
- config/: Configuration globale
"""

import sys
import os
import argparse

# Ajouter les répertoires au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.data_manager import DataManager
from models.transport_model import TransportModel


def run_smoke_test() -> int:
    """Exécute un test rapide en mode CLI (sans GUI)"""
    dm = DataManager()
    dm.generate_test_data(3, 4)

    model = TransportModel(verbose=False)
    created = model.create_model(dm.sources, dm.destinations, dm.costs, dm.supplies, dm.demands)
    if not created:
        print("[SmokeTest] Échec de création du modèle")
        return 1
    result = model.solve(timeout=10)
    if result is None:
        print("[SmokeTest] Échec de la résolution")
        return 2
    print("[SmokeTest] Statut:", result.status)
    print("[SmokeTest] Valeur optimale:", f"{result.optimal_value:.2f}" if result.optimal_value == result.optimal_value else "NaN")
    print("[SmokeTest] Contraintes:", result.constraints_satisfied)
    # Afficher quelques flux non nuls
    nz = [(k, v) for k, v in result.variables_dict.items() if v > 1e-6]
    print("[SmokeTest] Flux non nuls (top 5):", nz[:5])
    return 0


def main():
    """Point d'entrée principal de l'application"""
    parser = argparse.ArgumentParser(description="Transport Optimization System")
    parser.add_argument("--smoke-test", action="store_true", help="Exécuter un test rapide sans GUI")
    args, unknown = parser.parse_known_args()

    if args.smoke_test:
        # Ne pas importer PyQt si on est en mode test
        code = run_smoke_test()
        sys.exit(code)

    # Importer la GUI et PyQt uniquement si nécessaire
    from gui.main_window import TransportOptimizationGUI
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)

    # Créer et afficher la fenêtre principale
    window = TransportOptimizationGUI()
    window.show()

    # Optionnel: quitter automatiquement (utile en headless/offscreen)
    auto_exit_ms = os.environ.get("APP_AUTO_EXIT_MS")
    if auto_exit_ms and auto_exit_ms.isdigit():
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(int(auto_exit_ms), app.quit)

    # Optionnel: auto-lancer une résolution (utile pour tests headless)
    if os.environ.get("APP_AUTO_SOLVE", "0") in ("1", "true", "True"):
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(200, window._solve)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
