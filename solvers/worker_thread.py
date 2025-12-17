# solvers/worker_thread.py
"""Worker thread pour la résolution non-bloquante de l'optimisation"""

from PyQt6.QtCore import QThread, pyqtSignal, QObject
from models.transport_model import TransportModel, OptimizationResult
import numpy as np
from typing import List, Dict, Optional


class SolverWorker(QObject):
    """Worker pour l'exécution de la résolution en arrière-plan"""
    
    # Signaux
    started = pyqtSignal()
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)  # 0-100%
    
    def __init__(self):
        super().__init__()
        self.model = TransportModel(verbose=False)
        self.sources = None
        self.destinations = None
        self.costs = None
        self.supplies = None
        self.demands = None
        self.timeout = 300
        self.add_fixed_costs_data = None
        self.add_time_windows_data = None
        # Per-route variable bounds: {(i,j): (lb, ub)}
        self.var_bounds = {}
        # Advanced totals
        self.supply_eq = False
        self.demand_eq = False
        self.supply_min = None
        self.supply_max = None
        self.demand_min = None
        self.demand_max = None
    
    def set_problem_data(self,
                        sources: List[Dict],
                        destinations: List[Dict],
                        costs: np.ndarray,
                        supplies: List[float] = None,
                        demands: List[float] = None):
        """Configure les données du problème"""
        self.sources = sources
        self.destinations = destinations
        self.costs = costs
        self.supplies = supplies
        self.demands = demands
    
    def set_timeout(self, timeout: int):
        """Définit le timeout de résolution"""
        self.timeout = timeout
    
    def add_fixed_costs(self, fixed_costs: Dict):
        """Ajoute les coûts fixes"""
        self.add_fixed_costs_data = fixed_costs
    
    def add_time_windows(self, time_windows: Dict):
        """Ajoute les fenêtres de temps"""
        self.add_time_windows_data = time_windows

    def clear_route_constraints(self):
        """Réinitialise les bornes par route"""
        self.var_bounds = {}

    def forbid_route(self, i: int, j: int):
        """Interdit une route (x[i,j] = 0)"""
        self.var_bounds[(i, j)] = (0.0, 0.0)

    def set_route_upper_bound(self, i: int, j: int, ub: float):
        """Fixe une borne supérieure pour une route"""
        current = self.var_bounds.get((i, j), (0.0, None))
        self.var_bounds[(i, j)] = (max(0.0, float(current[0])), float(ub))

    def set_route_lower_bound(self, i: int, j: int, lb: float):
        """Fixe une borne inférieure pour une route"""
        current = self.var_bounds.get((i, j), (0.0, None))
        self.var_bounds[(i, j)] = (max(0.0, float(lb)), current[1])

    def set_advanced_constraints(self,
                                 supply_eq: bool,
                                 demand_eq: bool,
                                 supply_min,
                                 supply_max,
                                 demand_min,
                                 demand_max):
        self.supply_eq = bool(supply_eq)
        self.demand_eq = bool(demand_eq)
        self.supply_min = supply_min
        self.supply_max = supply_max
        self.demand_min = demand_min
        self.demand_max = demand_max
    
    def run(self):
        """Exécute la résolution (appelée depuis un thread séparé)"""
        try:
            self.started.emit()
            self.progress.emit(10)
            
            # Création du modèle
            # Appliquer les contraintes par route avant création
            if hasattr(self.model, 'set_var_bounds'):
                self.model.set_var_bounds(self.var_bounds)
            # Contraintes avancées globales
            if hasattr(self.model, 'set_advanced_constraints'):
                self.model.set_advanced_constraints(
                    supply_eq=self.supply_eq,
                    demand_eq=self.demand_eq,
                    supply_min=self.supply_min,
                    supply_max=self.supply_max,
                    demand_min=self.demand_min,
                    demand_max=self.demand_max,
                )
            success = self.model.create_model(
                self.sources,
                self.destinations,
                self.costs,
                self.supplies,
                self.demands
            )
            
            if not success:
                self.error.emit("Erreur lors de la création du modèle")
                return
            
            self.progress.emit(30)
            
            # Ajout des contraintes supplémentaires
            if self.add_time_windows_data:
                self.model.add_time_windows(self.add_time_windows_data)
            
            if self.add_fixed_costs_data:
                self.model.add_fixed_costs(self.add_fixed_costs_data)
            
            self.progress.emit(50)
            
            # Résolution
            result = self.model.solve(timeout=self.timeout)
            
            if result is None:
                self.error.emit("Erreur lors de la résolution du problème")
                return
            
            self.progress.emit(90)
            
            # Émission du résultat
            self.finished.emit(result)
            self.progress.emit(100)
            
        except Exception as e:
            self.error.emit(f"Erreur: {str(e)}")


class SolverThread(QThread):
    """Thread pour exécuter le worker"""
    
    finished = pyqtSignal(object)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = SolverWorker()
        self.worker.moveToThread(self)
        
        # Connexion des signaux
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.progress.connect(self.on_progress)
        self.started.connect(self.worker.run)
    
    def set_problem(self,
                   sources: List[Dict],
                   destinations: List[Dict],
                   costs: np.ndarray,
                   supplies: List[float] = None,
                   demands: List[float] = None):
        """Configure le problème"""
        self.worker.set_problem_data(sources, destinations, costs, supplies, demands)
    
    def set_timeout(self, timeout: int):
        """Définit le timeout"""
        self.worker.set_timeout(timeout)

    # --- Forward route constraint APIs to the worker ---
    def clear_route_constraints(self):
        self.worker.clear_route_constraints()

    def forbid_route(self, i: int, j: int):
        self.worker.forbid_route(i, j)

    def set_route_upper_bound(self, i: int, j: int, ub: float):
        self.worker.set_route_upper_bound(i, j, ub)

    def set_route_lower_bound(self, i: int, j: int, lb: float):
        self.worker.set_route_lower_bound(i, j, lb)

    def set_advanced_constraints(self, supply_eq: bool, demand_eq: bool,
                                 supply_min, supply_max, demand_min, demand_max):
        self.worker.set_advanced_constraints(supply_eq, demand_eq,
                                             supply_min, supply_max,
                                             demand_min, demand_max)
    
    def on_finished(self, result: OptimizationResult):
        """Appelé quand la résolution est terminée"""
        self.finished.emit(result)
        self.quit()
    
    def on_error(self, error_msg: str):
        """Appelé en cas d'erreur"""
        self.error.emit(error_msg)
        self.quit()
    
    def on_progress(self, value: int):
        """Appelé pour mettre à jour la progression"""
        self.progress.emit(value)
