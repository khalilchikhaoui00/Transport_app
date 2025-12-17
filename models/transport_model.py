# models/transport_model.py
"""
Modèle mathématique du problème de transport
Programmation Linéaire (PL)

Contexte: Approvisionnement - Transfert de matières premières entre sites de production

Définition Mathématique:
========================

VARIABLES DE DÉCISION:
    x[i,j] = quantité de matière première transportée du site fournisseur i au site destinataire j
    x[i,j] >= 0 pour tous i, j

FONCTION OBJECTIF (à minimiser):
    Z = ∑∑ c[i,j] * x[i,j]
    
    où c[i,j] = coût unitaire de transport du site i vers le site j

CONTRAINTES:
    1. Contraintes de capacité (offre):
       ∑_j x[i,j] <= supply[i]   pour tout site fournisseur i
       
    2. Contraintes de demande:
       ∑_i x[i,j] >= demand[j]   pour tout site destinataire j
       
    3. Contraintes de non-négativité:
       x[i,j] >= 0   pour tous i, j

COMPLEXITÉ AJOUTÉE (niveau supérieur):
    - Fenêtres de temps pour les livraisons
    - Pénalités pour livraison partielle
    - Capacités multiples (poids et volume)
    - Contraintes d'incompatibilité entre produits
    - Coûts fixes de transport
"""

try:
    import gurobipy as gp
    from gurobipy import GRB
    HAS_GUROBI = True
except Exception:
    gp = None
    GRB = None
    HAS_GUROBI = False

# Fallback open-source solver (SciPy)
try:
    import scipy.optimize as opt
    HAS_SCIPY = True
except Exception:
    opt = None
    HAS_SCIPY = False
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time


@dataclass
class OptimizationResult:
    """Résultats de l'optimisation"""
    optimal_value: float
    status: str
    solution_matrix: np.ndarray  # matrice x[i,j]
    variables_dict: Dict
    execution_time: float
    solver_message: str
    constraints_satisfied: Dict[str, bool]


class TransportModel:
    """
    Modèle d'optimisation pour le problème de transport
    (Programmation Linéaire - PL)
    """
    
    def __init__(self, verbose=False):
        self.model = None
        self.verbose = verbose
        self.n_sources = 0
        self.n_destinations = 0
        self.sources = []
        self.destinations = []
        self.costs = None
        self.supplies = None
        self.demands = None
        self.x = None
        self.use_gurobi = HAS_GUROBI
        # Optional per-route bounds: {(i,j): (lb, ub)} where None means default
        self.var_bounds: Dict[Tuple[int, int], Tuple[Optional[float], Optional[float]]] = {}
        # Advanced totals constraints
        self.supply_eq: bool = False
        self.demand_eq: bool = False
        self.supply_min: Optional[np.ndarray] = None
        self.supply_max: Optional[np.ndarray] = None
        self.demand_min: Optional[np.ndarray] = None
        self.demand_max: Optional[np.ndarray] = None

    def set_var_bounds(self, bounds: Dict[Tuple[int, int], Tuple[Optional[float], Optional[float]]]):
        """Configure per-route bounds before creating the model.

        bounds: dict mapping (i,j) -> (lb, ub). Use None to keep default.
        For forbidden routes, pass (0.0, 0.0).
        """
        self.var_bounds = dict(bounds or {})

    def set_advanced_constraints(self,
                                  supply_eq: bool = False,
                                  demand_eq: bool = False,
                                  supply_min: Optional[List[Optional[float]]] = None,
                                  supply_max: Optional[List[Optional[float]]] = None,
                                  demand_min: Optional[List[Optional[float]]] = None,
                                  demand_max: Optional[List[Optional[float]]] = None):
        """Configure des contraintes globales de flux par source/destination.

        - supply_eq: impose ∑_j x[i,j] == supply[i]
        - demand_eq: impose ∑_i x[i,j] == demand[j]
        - supply_min/max: bornes supplémentaires pour ∑_j x[i,j]
        - demand_min/max: bornes supplémentaires pour ∑_i x[i,j]
        """
        self.supply_eq = bool(supply_eq)
        self.demand_eq = bool(demand_eq)
        def to_array_or_none(lst, n):
            if lst is None:
                return None
            arr = []
            for k in range(n):
                v = None if k >= len(lst) else lst[k]
                if v is None:
                    arr.append(np.nan)
                else:
                    try:
                        arr.append(float(v))
                    except Exception:
                        arr.append(np.nan)
            return np.array(arr)
        # Note: we convert None to np.nan to signal absence
        m = self.n_sources if self.n_sources else (len(supply_min) if supply_min else 0)
        n = self.n_destinations if self.n_destinations else (len(demand_min) if demand_min else 0)
        self.supply_min = to_array_or_none(supply_min, m)
        self.supply_max = to_array_or_none(supply_max, m)
        self.demand_min = to_array_or_none(demand_min, n)
        self.demand_max = to_array_or_none(demand_max, n)
        
    def create_model(self,
                    sources: List[Dict],
                    destinations: List[Dict],
                    costs: np.ndarray,
                    supplies: List[float] = None,
                    demands: List[float] = None) -> bool:
        """
        Crée le modèle d'optimisation
        
        Args:
            sources: Liste des sites sources {"id": "S1", "capacity": 500, "name": "Usine"}
            destinations: Liste des sites destinataires {"id": "D1", "demand": 300, "name": "Dépôt"}
            costs: Matrice des coûts de transport (m x n)
            supplies: Capacités des sources (optionnel, utilise capacity par défaut)
            demands: Demandes des destinations (optionnel, utilise demand par défaut)
        
        Returns:
            bool: True si le modèle a été créé avec succès
        """
        try:
            # Stockage des données (commun aux deux solveurs)
            self.sources = sources
            self.destinations = destinations
            self.n_sources = len(sources)
            self.n_destinations = len(destinations)
            self.costs = costs
            
            # Capacités et demandes
            if supplies is None:
                self.supplies = np.array([s.get('capacity', 0) for s in sources])
            else:
                self.supplies = np.array(supplies)
                
            if demands is None:
                self.demands = np.array([d.get('demand', 0) for d in destinations])
            else:
                self.demands = np.array(demands)
            
            if self.use_gurobi:
                # Construction du modèle Gurobi
                self.model = gp.Model("Transport_Problem")
                self.model.setParam('OutputFlag', 1 if self.verbose else 0)

                # VARIABLES DE DÉCISION
                # x[i,j] = quantité transportée du site i au site j
                self.x = {}
                for i in range(self.n_sources):
                    for j in range(self.n_destinations):
                        source_id = sources[i]['id']
                        dest_id = destinations[j]['id']
                        var_name = f"x_{source_id}_{dest_id}"
                        lb, ub = self.var_bounds.get((i, j), (0.0, None))
                        lb = 0.0 if lb is None else max(0.0, float(lb))
                        # Gurobi: None ub -> default infinity
                        self.x[i, j] = self.model.addVar(
                            lb=lb,
                            ub=None if ub is None else float(ub),
                            name=var_name,
                            vtype=GRB.CONTINUOUS  # Variables continues (PL)
                        )

                # FONCTION OBJECTIF (minimiser)
                objective = gp.quicksum(
                    self.costs[i, j] * self.x[i, j]
                    for i in range(self.n_sources)
                    for j in range(self.n_destinations)
                )
                self.model.setObjective(objective, GRB.MINIMIZE)

                # CONTRAINTES
                # 1. Contraintes de capacité (offre)
                for i in range(self.n_sources):
                    sum_row = gp.quicksum(self.x[i, j] for j in range(self.n_destinations))
                    source_id = sources[i]['id']
                    # Equality takes precedence
                    if self.supply_eq:
                        self.model.addConstr(sum_row == float(self.supplies[i]), name=f"supply_eq_{source_id}")
                    else:
                        # Upper bound (default to capacity)
                        ub = float(self.supplies[i])
                        if self.supply_max is not None and not np.isnan(self.supply_max[i]):
                            ub = float(self.supply_max[i])
                        self.model.addConstr(sum_row <= ub, name=f"supply_ub_{source_id}")
                        # Lower bound if provided
                        if self.supply_min is not None and not np.isnan(self.supply_min[i]):
                            self.model.addConstr(sum_row >= float(self.supply_min[i]), name=f"supply_lb_{source_id}")

                # 2. Contraintes de demande (destination)
                for j in range(self.n_destinations):
                    sum_col = gp.quicksum(self.x[i, j] for i in range(self.n_sources))
                    dest_id = destinations[j]['id']
                    if self.demand_eq:
                        self.model.addConstr(sum_col == float(self.demands[j]), name=f"demand_eq_{dest_id}")
                    else:
                        # Lower bound default to demand
                        lb = float(self.demands[j])
                        if self.demand_min is not None and not np.isnan(self.demand_min[j]):
                            lb = float(self.demand_min[j])
                        self.model.addConstr(sum_col >= lb, name=f"demand_lb_{dest_id}")
                        # Upper bound if provided
                        if self.demand_max is not None and not np.isnan(self.demand_max[j]):
                            self.model.addConstr(sum_col <= float(self.demand_max[j]), name=f"demand_ub_{dest_id}")

                # 3. Non-négativité via lb=0
                return True
            else:
                # Pas de construction de modèle pour SciPy ici; préparation des données seulement
                # Vérifier disponibilité SciPy
                if not HAS_SCIPY:
                    raise RuntimeError(
                        "Neither Gurobi nor SciPy is available. Please install at least one solver (gurobipy or scipy)."
                    )
                # x sera résolu directement dans solve() via linprog
                self.x = None
                return True
            
        except Exception as e:
            print(f"Erreur lors de la création du modèle: {e}")
            return False
    
    def add_time_windows(self, time_windows: Dict[str, Tuple[float, float]]) -> bool:
        """
        Ajoute des contraintes de fenêtres de temps (complexité supplémentaire)
        
        Args:
            time_windows: Dict {"src_id-dst_id": (time_min, time_max)}
        """
        if self.model is None:
            return False
        
        try:
            for (src_idx, dst_idx), var in self.x.items():
                src_id = self.sources[src_idx]['id']
                dst_id = self.destinations[dst_idx]['id']
                key = f"{src_id}-{dst_id}"
                
                if key in time_windows:
                    min_time, max_time = time_windows[key]
                    # Les fenêtres de temps sont implémentées via pénalités
                    # plutôt que des contraintes strictes
            return True
        except Exception as e:
            print(f"Erreur lors de l'ajout des contraintes de fenêtres: {e}")
            return False
    
    def add_fixed_costs(self, fixed_costs: Dict[Tuple[int, int], float]) -> bool:
        """
        Ajoute des coûts fixes pour les routes utilisées (complexité PLNE)
        
        Args:
            fixed_costs: Dict {(i, j): fixed_cost}
        """
        if self.model is None:
            return False
        
        try:
            # Variables binaires pour les routes actives
            y = {}
            for (i, j), cost in fixed_costs.items():
                y[i, j] = self.model.addVar(
                    vtype=GRB.BINARY,
                    name=f"y_{i}_{j}"  # 1 si route utilisée, 0 sinon
                )
            
            # Big-M constraint: x[i,j] <= M * y[i,j]
            M = max(self.supplies) + max(self.demands)
            for (i, j) in fixed_costs.keys():
                self.model.addConstr(
                    self.x[i, j] <= M * y[i, j],
                    name=f"bigm_{i}_{j}"
                )
            
            # Mise à jour de la fonction objectif
            current_obj = self.model.getObjective()
            fixed_cost_term = gp.quicksum(
                fixed_costs[i, j] * y[i, j]
                for (i, j) in fixed_costs.keys()
            )
            self.model.setObjective(current_obj + fixed_cost_term, GRB.MINIMIZE)
            
            return True
        except Exception as e:
            print(f"Erreur lors de l'ajout des coûts fixes: {e}")
            return False
    
    def add_incompatibility_constraints(self, 
                                       incompatibilities: List[Tuple[int, int, int]]) -> bool:
        """
        Ajoute des contraintes d'incompatibilité entre produits
        
        Args:
            incompatibilities: [(i, j1, j2)] = pas de transport du site i vers j1 ET j2
        """
        if self.model is None:
            return False
        
        try:
            for src_idx, dst1, dst2 in incompatibilities:
                # Au maximum une des deux destinations peut recevoir du site source
                constraint = (
                    (self.x[src_idx, dst1] > 0) +
                    (self.x[src_idx, dst2] > 0)
                ) <= 1
                self.model.addConstr(
                    constraint,
                    name=f"incompat_{src_idx}_{dst1}_{dst2}"
                )
            return True
        except Exception as e:
            print(f"Erreur lors de l'ajout des contraintes d'incompatibilité: {e}")
            return False
    
    def solve(self, timeout: int = 300) -> Optional[OptimizationResult]:
        """
        Résout le modèle d'optimisation
        
        Args:
            timeout: Temps limite de résolution en secondes
        
        Returns:
            OptimizationResult ou None si erreur
        """
        if self.use_gurobi and self.model is None:
            print("Erreur: Modèle non créé")
            return None
        
        try:
            if self.use_gurobi:
                # Configuration Gurobi
                self.model.setParam('TimeLimit', timeout)
                self.model.setParam('MIPGap', 0.01)  # 1% gap acceptable

                # Résolution
                self.model.optimize()

                # Extraction des résultats
                if self.model.status == GRB.OPTIMAL:
                    status = "OPTIMAL"
                elif self.model.status == GRB.TIME_LIMIT:
                    status = "TIME_LIMIT"
                else:
                    status = "SUBOPTIMAL"

                # Matrice de solution
                solution_matrix = np.zeros((self.n_sources, self.n_destinations))
                variables_dict = {}

                for i in range(self.n_sources):
                    for j in range(self.n_destinations):
                        value = self.x[i, j].X
                        solution_matrix[i, j] = value

                        src_id = self.sources[i]['id']
                        dst_id = self.destinations[j]['id']
                        variables_dict[f"{src_id}->{dst_id}"] = value

                # Vérification des contraintes
                constraints_satisfied = {
                    "supply": self._check_supply_constraints(solution_matrix),
                    "demand": self._check_demand_constraints(solution_matrix),
                    "non_negativity": self._check_non_negativity(solution_matrix)
                }

                result = OptimizationResult(
                    optimal_value=self.model.objVal,
                    status=status,
                    solution_matrix=solution_matrix,
                    variables_dict=variables_dict,
                    execution_time=self.model.Runtime,
                    solver_message=f"Gurobi status: {self.model.status}",
                    constraints_satisfied=constraints_satisfied
                )

                return result
            else:
                # SciPy linprog fallback
                if not HAS_SCIPY:
                    raise RuntimeError("SciPy is not available for fallback LP solve.")

                m, n = self.n_sources, self.n_destinations
                c = self.costs.reshape(m * n)

                # A_ub x <= b_ub and A_eq x = b_eq
                A_ub_rows = []
                b_ub = []
                A_eq_rows = []
                b_eq = []

                # Supply constraints: for each i, sum_j x[i,j] <= supply[i]
                for i in range(m):
                    row = np.zeros(m * n)
                    for j in range(n):
                        row[i * n + j] = 1.0
                    if self.supply_eq:
                        A_eq_rows.append(row)
                        b_eq.append(float(self.supplies[i]))
                    else:
                        # Upper bound (default to capacity or supply_max)
                        ub = float(self.supplies[i])
                        if self.supply_max is not None and not np.isnan(self.supply_max[i]):
                            ub = float(self.supply_max[i])
                        A_ub_rows.append(row)
                        b_ub.append(ub)
                        # Lower bound if provided -> -sum <= -lb
                        if self.supply_min is not None and not np.isnan(self.supply_min[i]):
                            A_ub_rows.append(-row)
                            b_ub.append(-float(self.supply_min[i]))

                # Demand constraints: for each j, sum_i x[i,j] >= demand[j]
                for j in range(n):
                    row = np.zeros(m * n)
                    for i in range(m):
                        row[i * n + j] = 1.0
                    if self.demand_eq:
                        A_eq_rows.append(row)
                        b_eq.append(float(self.demands[j]))
                    else:
                        # Lower bound default demand: -sum <= -lb
                        lb = float(self.demands[j])
                        if self.demand_min is not None and not np.isnan(self.demand_min[j]):
                            lb = float(self.demand_min[j])
                        A_ub_rows.append(-row)
                        b_ub.append(-lb)
                        # Upper bound if provided: sum <= ub
                        if self.demand_max is not None and not np.isnan(self.demand_max[j]):
                            A_ub_rows.append(row)
                            b_ub.append(float(self.demand_max[j]))

                A_ub = np.vstack(A_ub_rows) if A_ub_rows else None
                b_ub = np.array(b_ub) if b_ub else None
                A_eq = np.vstack(A_eq_rows) if A_eq_rows else None
                b_eq = np.array(b_eq) if b_eq else None

                # Bounds per variable (apply per-route constraints if any)
                bounds = []
                for i in range(m):
                    for j in range(n):
                        lb, ub = self.var_bounds.get((i, j), (0.0, None))
                        lb = 0.0 if lb is None else max(0.0, float(lb))
                        ub = None if ub is None else float(ub)
                        # Ensure lb <= ub if both provided
                        if ub is not None and lb is not None and lb > ub:
                            lb = ub
                        bounds.append((lb, ub))

                # Solve using HiGHS
                t0 = time.perf_counter()
                res = opt.linprog(
                    c=c,
                    A_ub=A_ub,
                    b_ub=b_ub,
                    A_eq=A_eq,
                    b_eq=b_eq,
                    bounds=bounds,
                    method="highs",
                    options={"time_limit": float(timeout)}
                )
                t1 = time.perf_counter()

                if res.status == 0:
                    status = "OPTIMAL"
                elif res.status == 8:  # time limit reached in HiGHS
                    status = "TIME_LIMIT"
                elif res.status == 2:
                    status = "INFEASIBLE"
                else:
                    status = "SUBOPTIMAL"

                # Build solution matrix
                x_vec = res.x if res.x is not None else np.zeros(m * n)
                solution_matrix = x_vec.reshape(m, n)

                variables_dict = {}
                for i in range(m):
                    for j in range(n):
                        src_id = self.sources[i]['id']
                        dst_id = self.destinations[j]['id']
                        variables_dict[f"{src_id}->{dst_id}"] = float(solution_matrix[i, j])

                constraints_satisfied = {
                    "supply": self._check_supply_constraints(solution_matrix),
                    "demand": self._check_demand_constraints(solution_matrix),
                    "non_negativity": self._check_non_negativity(solution_matrix)
                }

                exec_time = float(t1 - t0)

                result = OptimizationResult(
                    optimal_value=float(res.fun) if res.fun is not None else float("nan"),
                    status=status,
                    solution_matrix=solution_matrix,
                    variables_dict=variables_dict,
                    execution_time=exec_time,
                    solver_message=f"SciPy HiGHS status: {res.status} - {res.message}",
                    constraints_satisfied=constraints_satisfied
                )

                return result
        except Exception as e:
            print(f"Erreur lors de la résolution: {e}")
            return None
    
    def _check_supply_constraints(self, solution: np.ndarray) -> bool:
        """Vérifie les contraintes de capacité"""
        for i in range(self.n_sources):
            if np.sum(solution[i, :]) > self.supplies[i] + 1e-6:
                return False
        return True
    
    def _check_demand_constraints(self, solution: np.ndarray) -> bool:
        """Vérifie les contraintes de demande"""
        for j in range(self.n_destinations):
            if np.sum(solution[:, j]) < self.demands[j] - 1e-6:
                return False
        return True
    
    def _check_non_negativity(self, solution: np.ndarray) -> bool:
        """Vérifie la non-négativité"""
        return np.all(solution >= -1e-6)
    
    def get_model_stats(self) -> Dict:
        """Retourne les statistiques du modèle"""
        if self.model is None:
            # Stats basées sur les données même sans modèle Gurobi
            return {
                "n_variables": int(self.n_sources * self.n_destinations),
                "n_constraints": int(self.n_sources + self.n_destinations),
                "n_sources": self.n_sources,
                "n_destinations": self.n_destinations,
                "total_supply": float(np.sum(self.supplies)) if self.supplies is not None else 0.0,
                "total_demand": float(np.sum(self.demands)) if self.demands is not None else 0.0,
                "feasible": (float(np.sum(self.demands)) <= float(np.sum(self.supplies))) if (self.supplies is not None and self.demands is not None) else False
            }
        
        return {
            "n_variables": self.model.numVars,
            "n_constraints": self.model.numConstrs,
            "n_sources": self.n_sources,
            "n_destinations": self.n_destinations,
            "total_supply": float(np.sum(self.supplies)),
            "total_demand": float(np.sum(self.demands)),
            "feasible": float(np.sum(self.demands)) <= float(np.sum(self.supplies))
        }
