"""Configuration globale de l'application (moved to proper module)
"""

APP_NAME = "Transport Optimization System"
APP_VERSION = "1.0.0"
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900

# Gurobi settings
GUROBI_TIMEOUT = 300  # secondes
GUROBI_MIP_GAP = 0.01  # 1% gap acceptable

# Threading
MAX_THREADS = 4

# Colors
PRIMARY_COLOR = "#218EAA"
SUCCESS_COLOR = "#06A77D"
WARNING_COLOR = "#E66100"
ERROR_COLOR = "#C0152F"
BACKGROUND_COLOR = "#F5F5F5"

# Units and currency
CAPACITY_UNIT = "tonnes"
FLOW_UNIT = "tonnes"
CURRENCY_SYMBOL = "DT"
COST_UNIT = f"{CURRENCY_SYMBOL}/tonne"
