# models/data_manager.py
"""Gestion des données pour le modèle de transport"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class DataManager:
    """Gère le chargement, validation et sauvegarde des données"""
    
    def __init__(self):
        self.sources = []
        self.destinations = []
        self.costs = None
        self.supplies = None
        self.demands = None
    
    def load_from_json(self, filepath: str) -> bool:
        """Charge les données depuis un fichier JSON"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.sources = data.get('sites', [])
            self.destinations = data.get('distribution_centers', [])
            self.costs = np.array(data.get('transport_costs', []))
            
            return self.validate_data()
        except Exception as e:
            print(f"Erreur lors du chargement: {e}")
            return False
    
    def validate_data(self) -> bool:
        """Valide la cohérence des données"""
        if not self.sources or not self.destinations:
            print("Erreur: Sites ou centres de distribution manquants")
            return False
        
        if self.costs is None or self.costs.shape != (len(self.sources), len(self.destinations)):
            print("Erreur: Matrice de coûts invalide")
            return False
        
        # Extraire les capacités et demandes
        self.supplies = np.array([s.get('capacity', 0) for s in self.sources])
        self.demands = np.array([d.get('demand', 0) for d in self.destinations])
        
        # Vérifier que l'offre >= demande
        if np.sum(self.supplies) < np.sum(self.demands):
            print("Avertissement: L'offre totale est inférieure à la demande totale")
        
        return True
    
    def save_to_json(self, filepath: str) -> bool:
        """Sauvegarde les données dans un fichier JSON"""
        try:
            data = {
                'sites': self.sources,
                'distribution_centers': self.destinations,
                'transport_costs': self.costs.tolist() if self.costs is not None else []
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Erreur lors de la sauvegarde: {e}")
            return False
    
    def add_source(self, source_id: str, name: str, capacity: float):
        """Ajoute une source (site de production)"""
        self.sources.append({
            'id': source_id,
            'name': name,
            'capacity': capacity
        })
        self._reset_costs()
    
    def add_destination(self, dest_id: str, name: str, demand: float):
        """Ajoute une destination (centre de distribution)"""
        self.destinations.append({
            'id': dest_id,
            'name': name,
            'demand': demand
        })
        self._reset_costs()
    
    def _reset_costs(self):
        """Réinitialise la matrice de coûts"""
        self.costs = np.zeros((len(self.sources), len(self.destinations)))
    
    def set_cost(self, source_idx: int, dest_idx: int, cost: float):
        """Définit le coût de transport"""
        if self.costs is not None and source_idx < len(self.sources) and dest_idx < len(self.destinations):
            self.costs[source_idx, dest_idx] = cost
    
    def get_source_by_id(self, source_id: str) -> Optional[Dict]:
        """Récupère une source par son ID"""
        for source in self.sources:
            if source['id'] == source_id:
                return source
        return None
    
    def get_destination_by_id(self, dest_id: str) -> Optional[Dict]:
        """Récupère une destination par son ID"""
        for dest in self.destinations:
            if dest['id'] == dest_id:
                return dest
        return None
    
    def generate_test_data(self, n_sources: int = 3, n_destinations: int = 4) -> bool:
        """Génère des données de test aléatoires"""
        self.sources = []
        self.destinations = []
        
        # Créer les sources
        for i in range(n_sources):
            self.sources.append({
                'id': f'S{i+1}',
                'name': f'Usine {i+1}',
                'capacity': np.random.uniform(400, 600)
            })
        
        # Créer les destinations
        for j in range(n_destinations):
            self.destinations.append({
                'id': f'D{j+1}',
                'name': f'Dépôt {j+1}',
                'demand': np.random.uniform(200, 350)
            })
        
        # Créer la matrice de coûts aléatoire
        self.costs = np.random.uniform(10, 50, (n_sources, n_destinations))
        
        return self.validate_data()
