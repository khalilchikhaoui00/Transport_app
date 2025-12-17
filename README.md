# Transport Optimization System

A GUI application for solving the classic Transportation Problem (linear programming) with a clean PyQt6 interface. It supports two solver backends:

- Gurobi (if `gurobipy` is installed)
- Fallback open-source solver using SciPy's HiGHS (`scipy.optimize.linprog`)

## Features
- Data entry for sources, destinations, and transport cost matrix
- Test data generator
- Progress and results view with matplotlib charts
- JSON import/export for datasets
- Graceful fallback when Gurobi is not available

## Requirements
- Python 3.10+
- PyQt6, numpy, matplotlib, scipy (see `requirements.txt`)
- Optional: `gurobipy` (requires a Gurobi license)

## Setup

```zsh
# From the project root
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# Optional: if you have Gurobi available
# pip install gurobipy
```

## Run

```zsh
source .venv/bin/activate
python main.py
```

If Gurobi is unavailable, the app will use SciPy's HiGHS solver to compute an optimal solution.

### Headless or missing Qt xcb plugin
If you encounter an error about the Qt "xcb" platform plugin on Linux (common on headless servers or minimal distros), either:

- Install the system packages providing the plugin (example on Debian/Ubuntu):
  - libxcb-cursor0, libxkbcommon-x11-0, libxcb-xinerama0, libxcb-randr0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1
  - Then run the GUI again.
- Or run a CLI smoke test without GUI:

```zsh
source .venv/bin/activate
python main.py --smoke-test
```

This will solve a small random instance and print the result to the console.

## Notes
- The PyQt6 QtChart import is optional; if not available, charts relying on that module are disabled automatically.
- SciPy fallback implements standard constraints:
  - Supply: \(\sum_j x_{ij} \leq \text{supply}_i\)
  - Demand: \(\sum_i x_{ij} \geq \text{demand}_j\) (converted to \(-\sum_i x_{ij} \leq -\text{demand}_j\))
  - Non-negativity: \(x_{ij} \geq 0\)

## Troubleshooting
- If the GUI does not start, ensure your display environment is set up (e.g. X11/Wayland) and PyQt6 is installed in the active venv.
- For Gurobi, ensure your license is set correctly and `gurobipy` matches the installed Gurobi version.
