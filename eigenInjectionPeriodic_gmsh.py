#!/usr/bin/python

"""
  Compute eigen values for EHD injection problem between parallel plates
  with PERIODIC boundary conditions in the horizontal direction.

  Reads a graded Gmsh mesh from XDMF (graded_injection*.xdmf by default).
  Computes for only one value of LX (wavelength of the perturbation)
  Can plot graphics in xdmf format (parallel)

"""
import matplotlib.pyplot as plt
from dolfin import *
import sys,math,os
import time as tt
import numpy as np
from computeEigenPeriodic import *
from plane_injection import *
import argparse
import meshio


# Test for PETSc and SLEPc
if not has_linear_algebra_backend("PETSc"):
    print("DOLFIN has not been configured with PETSc. Exiting.")
    exit()

if not has_slepc():
    print("DOLFIN has not been configured with SLEPc. Exiting.")
    exit()


parameters["allow_extrapolation"] = True

#**************************************************************
#       MAIN
#**************************************************************

# Options from command line ====================================
parser = argparse.ArgumentParser()
parser.add_argument("--Cinj", dest="Cinj", help = "Injection number (def=10.)", type=float, default=10.)
parser.add_argument("--LX", dest="LX", help = "Horizontal length / wavelength (def=0.5)", type=float, default = 0.5)
parser.add_argument("--LY", dest="LY", help = "Vertical length (def=1.0)", type=float, default = 1.0)
parser.add_argument("--nev", dest="nev", help = "Number of eigenvalues (def=1)", type=int, default =1)
parser.add_argument("--hh", dest="hh", help = "cell size (def=0.01)", type=float, default =0.01)
parser.add_argument("--ou", dest="ou", help = "Order of velocity element (def=2)", type=int, default =2)
parser.add_argument("--op", dest="op", help = "Order of pressure element (def=1)", type=int, default =1)
parser.add_argument("--ophi", dest="ophi", help = "Order of electric element (def=2)", type=int, default =2)
parser.add_argument("--oq", dest="oq", help = "Order of charge element (def=1)", type=int, default =1)
parser.add_argument("--logLevel", dest="logLevel", help = "Verbosity: 1 high (def=20)", type=int, default =20)
parser.add_argument("--savePlot", dest="savePlot", help = "1-> save eigenfunctions for all modes up to nev", type=int, default =0)
parser.add_argument("--outdir", dest="outdir", help = "Output directory for results (def=results)", type=str, default ="results")
parser.add_argument("--mesh", dest="mesh_path", help = "XDMF mesh file (def=graded_injection.xdmf)", type=str, default ="graded_injection.xdmf")
parser.add_argument("--facets", dest="facets_path", help = "XDMF facets file (def=graded_injection_facets.xdmf)", type=str, default ="graded_injection_facets.xdmf")
parser.add_argument("--useRect", dest="useRect", help = "1-> build RectangleMesh instead of XDMF (def=0)", type=int, default =0)
parser.parse_args()
args = parser.parse_args()

# Parameters ===================================================
Cinj = args.Cinj
LX   = args.LX
nev  = args.nev
hh   = args.hh
order_u = args.ou
order_p = args.op
order_phi = args.ophi
order_q = args.oq
logLevel = args.logLevel
LY = args.LY
savePlot = args.savePlot
outdir = args.outdir
mesh_path = args.mesh_path
facets_path = args.facets_path
useRect = args.useRect

# level of verbosity
set_log_level(logLevel)

mpi_comm = MPI.comm_world
myRank = MPI.rank(mpi_comm)
mySize = MPI.size(mpi_comm)

# Create output directory if it doesn't exist
if myRank == 0:
    if not os.path.exists(outdir):
        os.makedirs(outdir)
MPI.barrier(mpi_comm)


def mesh_extents(mesh):
    coords = mesh.coordinates()
    if coords.size == 0:
        local_xmin = 1.0e30
        local_xmax = -1.0e30
        local_ymin = 1.0e30
        local_ymax = -1.0e30
    else:
        local_xmin = np.min(coords[:, 0])
        local_xmax = np.max(coords[:, 0])
        local_ymin = np.min(coords[:, 1])
        local_ymax = np.max(coords[:, 1])

    comm = mesh.mpi_comm()
    x_min = MPI.min(comm, local_xmin)
    x_max = MPI.max(comm, local_xmax)
    y_min = MPI.min(comm, local_ymin)
    y_max = MPI.max(comm, local_ymax)
    return x_min, x_max, y_min, y_max


def load_gmsh_mesh(mesh_path, facets_path):
    mesh = Mesh()
    with XDMFFile(mpi_comm, mesh_path) as xdmf:
        xdmf.read(mesh)

    boundaries = None
    if os.path.exists(facets_path):
        mvc = MeshValueCollection("size_t", mesh, mesh.topology().dim() - 1)
        with XDMFFile(mpi_comm, facets_path) as xdmf:
            xdmf.read(mvc, "gmsh:physical")
        boundaries = MeshFunction("size_t", mesh, mvc)

    return mesh, boundaries


# Mesh ==========================================================
if useRect == 1 or (not os.path.exists(mesh_path)):
    # number of intervals on each direction
    nx = int(LX/hh)
    ny = int(LY/hh)

    mesh = RectangleMesh(Point(0, 0), Point(LX, LY), nx, ny, 'crossed')
    x_min, x_max, y_min, y_max = 0.0, LX, 0.0, LY

    # Boundary subdomains (top and bottom only)
    boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundaries.set_all(0)
    class Top(SubDomain):
        def inside(self, x, on_boundary):
            return bool(abs(x[1] - LY) < DOLFIN_EPS and on_boundary)
    class Bottom(SubDomain):
        def inside(self, x, on_boundary):
            return bool(abs(x[1]) < DOLFIN_EPS and on_boundary)
    Top().mark(boundaries, 3)
    Bottom().mark(boundaries, 1)
else:
    mesh, boundaries = load_gmsh_mesh(mesh_path, facets_path)
    x_min, x_max, y_min, y_max = mesh_extents(mesh)
    LX = x_max - x_min
    LY = y_max - y_min

    if boundaries is None:
        boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
        boundaries.set_all(0)
        class Top(SubDomain):
            def inside(self, x, on_boundary):
                return bool(abs(x[1] - y_max) < DOLFIN_EPS and on_boundary)
        class Bottom(SubDomain):
            def inside(self, x, on_boundary):
                return bool(abs(x[1] - y_min) < DOLFIN_EPS and on_boundary)
        Top().mark(boundaries, 3)
        Bottom().mark(boundaries, 1)


# Periodic boundary condition =====================================
class PeriodicBoundary(SubDomain):
    """
    Map the right boundary (x = x_max) to the left boundary (x = x_min)
    for periodic boundary conditions in the x-direction.
    """

    def inside(self, x, on_boundary):
        return bool(abs(x[0] - x_min) < DOLFIN_EPS and on_boundary)

    def map(self, x, y):
        y[0] = x[0] - LX
        y[1] = x[1]

periodic_boundary = PeriodicBoundary()


# Name of the output file (indicate periodic BC)
file_name = os.path.join(outdir, "C-{:05.2f}-LX-{:06.4f}-hh-{:06.4f}-periodic.dat".format(Cinj, LX, hh))

# Compute electric field on injector
Es = electric_field_on_injector(Cinj)

if myRank == 0:
    fout = open(file_name,"w")
    fout.write("# Cinj       : {:f}\n".format(Cinj))
    fout.write("# LX         : {:f}\n".format(LX))
    fout.write("# LY         : {:f}\n".format(LY))
    fout.write("# nev        : {:d}\n".format(nev))
    fout.write("# hh         : {:f}\n".format(hh))
    fout.write("# BC         : periodic\n")
    fout.write("# mesh       : {:s}\n".format(mesh_path))
    fout.write("# facets     : {:s}\n".format(facets_path))
    fout.write("# \n")
    line = "# 1:LX"
    for ii in range(nev):
        line += "  {:2d}:T{:02d}".format(ii+2, ii+1)
    line += "\n"
    fout.write(line)


# Compute eigenvalues ============================================
time0 = tt.perf_counter()
eigval, eigU, eigP, eigPhi, eigQ = computeEigenAllPeriodic(Cinj, mesh, boundaries, nev,
      order_u, order_p, order_phi, order_q, periodic_boundary)
time1 = tt.perf_counter()

if myRank == 0:
    print("LX: ", LX, ": ", eigval)
    print( "Execution time : {:f} s".format(time1 - time0))
    line = "{:6.4f}".format(LX)
    for ii in range(nev):
        line += "  {:9.6e}".format(eigval[ii])
    line += "\n"
    fout.write(line)

# Save plots of eigenfunctions to a single XDMF file
if savePlot == 1:
    file_plot = os.path.join(outdir, "C-{:05.2f}-LX-{:06.4f}-hh-{:06.4f}-periodic.xdmf".format(Cinj, LX, hh))
    f = XDMFFile(file_plot)
    f.parameters["functions_share_mesh"] = True
    f.parameters["rewrite_function_mesh"] = False
    for ind in range(nev):
        # Rename functions for clarity in visualization
        eigU[ind].rename("velocity", "Velocity field")
        eigP[ind].rename("pressure", "Pressure field")
        eigPhi[ind].rename("potential", "Electric potential")
        eigQ[ind].rename("charge", "Electric charge")
        # Write all fields with eigenvalue index as time step
        f.write(eigU[ind], float(ind))
        f.write(eigP[ind], float(ind))
        f.write(eigPhi[ind], float(ind))
        f.write(eigQ[ind], float(ind))
    f.close()


if myRank == 0:
    fout.close()
