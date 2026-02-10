# EHD Injection Eigenvalue Solver

This repository contains scripts for computing eigenvalues in Electrohydrodynamic (EHD) injection problems between parallel plates using the FEniCS finite element library.

## Scripts Overview

### Core Modules

- **`plane_injection.py`**: Module containing functions for computing electric charge and field profiles in planar injection problems. Includes functions like `electric_field_on_injector()`, `Q0()`, and `dQ0()` for charge distribution calculations.

- **`computeEigen.py`**: Core eigenvalue computation module for the EHD  problem. Uses CG2 elements for velocity/temperature and CG1 for pressure. Includes stream function computation and interpolation utilities.

- **`computeEigenPeriodic.py`**: Similar to `computeEigen.py` but implements periodic boundary conditions for EHD injection problems.

### Solver Entry Points

- **`eigenInjection.py`**: Main solver for EHD injection eigenvalue problems with noslip or symmetry boundary conditions on lateral walls. Computes eigenvalues for a single LX value.

- **`eigenInjectionPeriodic.py`**: Main solver with periodic boundary conditions in the horizontal direction. Suitable for studying perturbations with specific wavelengths.

- **`eigenInjectionPeriodic_gmsh.py`**: Periodic solver that reads a graded Gmsh mesh from XDMF (default: `graded_injection.xdmf` and `graded_injection_facets.xdmf`). Falls back to a rectangular mesh if needed.

## Common Workflows

### 1. Eigenvalue Computation (Standard BCs)
Run eigenvalue analysis with default parameters:
```bash
python eigenInjection.py
```

Run with custom parameters:
```bash
python eigenInjection.py --Cinj 10.0 --LX 0.614 --LY 1.0 --nev 5 --hh 0.01
```

### 2. Eigenvalue Computation (Periodic BCs)
For periodic boundary conditions:
```bash
python eigenInjectionPeriodic.py --Cinj 10.0 --LX 0.614 --LY 1.0 --nev 5 --hh 0.01
```

### 3. Eigenvalue Computation (Periodic BCs + Gmsh Mesh)
```bash
python eigenInjectionPeriodic_gmsh.py --Cinj 10.0 --nev 5
```

## Command Line Arguments

Both main solvers accept the following arguments:

- `--Cinj`: Injection number (default: 10.0 for periodic, varies for standard)
- `--LX`: Horizontal length / wavelength (default: 0.5)
- `--LY`: Vertical length (default: 1.0)
- `--nev`: Number of eigenvalues to compute (default: 1)
- `--hh`: Mesh cell size (default: 0.01)
- `--ou`: Order of velocity element (default: 2)
- `--op`: Order of pressure element (default: 1)
- `--ophi`: Order of electric potential element (default: 2)
- `--oq`: Order of charge element (default: 1)
- `--logLevel`: Verbosity level (default: 20)
- `--slip`: Boundary condition type (1=symmetry, 0=noslip) for standard solver
- `--savePlot`: Save eigenfunction plots (0=no, 1=yes)

## Mesh Generation (Gmsh)

Use the Gmsh pipeline to build a single-region, bump-refined mesh and convert it to XDMF:

```bash
python make_gmsh_mesh.py --hx 0.02 --hy 0.01 --bump-x 0.2 --bump-y 0.2
```

The default geometry file is `graded_injection.geo`. It defines a single rectangular
domain and applies bump refinement on all four boundaries.

## Output Files

Results are saved in the `results/` directory with filenames like:
- `C-{Cinj:05.2f}-LX-{LX:06.4f}-hh-{hh:06.4f}.h5` and `.xdmf` for standard BCs
- `C-{Cinj:05.2f}-LX-{LX:06.4f}-hh-{hh:06.4f}-periodic.h5` and `.xdmf` for periodic BCs

## Dependencies

- FEniCS (with PETSc and SLEPc)
- NumPy
- SciPy
- Matplotlib
- Gmsh (for mesh generation)
- meshio (for .msh to .xdmf conversion)

## Notes

- Requires FEniCS configured with PETSc and SLEPc for eigenvalue computations
- Adjust Python command (`python` vs `python3`) based on your environment
- For large problems, consider running in parallel with appropriate FEniCS configuration