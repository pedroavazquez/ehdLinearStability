#!/usr/bin/python

"""
  Compute eigen values for EHD injection problem between parallel plates
  with PERIODIC boundary conditions in the horizontal direction.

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
parser.add_argument("--savePlot", dest="savePlot", help = "1-> save plot of eigenfunctions (need ind)", type=int, default =0)
parser.add_argument("--saveInd", dest="saveInd", help = "index of the eigenvalue to save the plots", type=int, default =0)
parser.add_argument("--outdir", dest="outdir", help = "Output directory for results (def=results)", type=str, default ="results")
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
saveInd = args.saveInd
outdir = args.outdir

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

# Name of the output file (indicate periodic BC)
file_name = os.path.join(outdir, "C-{:05.2f}-LX-{:06.4f}-hh-{:06.4f}-periodic.dat".format(Cinj, LX, hh))

# Compute electric field on injector
Es = electric_field_on_injector( Cinj)

if myRank == 0:
    fout = open(file_name,"w")
    fout.write("# Cinj       : {:f}\n".format(Cinj))
    fout.write("# LX         : {:f}\n".format(LX))
    fout.write("# nev        : {:d}\n".format(nev))
    fout.write("# hh         : {:f}\n".format(hh))
    fout.write("# BC         : periodic\n")
    fout.write("# \n")
    line = "# 1:LX"
    for ii in range(nev):
        line += "  {:2d}:T{:02d}".format(ii+2, ii+1)
    line += "\n"
    fout.write(line)


# Periodic boundary condition =====================================
class PeriodicBoundary(SubDomain):
    """
    Map the right boundary (x = LX) to the left boundary (x = 0)
    for periodic boundary conditions in the x-direction.
    """

    def inside(self, x, on_boundary):
        # Return True if on left boundary (x = 0) AND NOT on top/bottom corners
        return bool(abs(x[0]) < DOLFIN_EPS and on_boundary)

    def map(self, x, y):
        # Map right boundary to left boundary
        y[0] = x[0] - LX
        y[1] = x[1]

periodic_boundary = PeriodicBoundary()


# Boundary conditions for top and bottom only ======================
class Top(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[1] - LY) < DOLFIN_EPS and on_boundary)

class Bottom(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[1] ) < DOLFIN_EPS and on_boundary)

top    = Top()
bottom = Bottom()

# Mesh ==========================================================

# number of intervals on each direction
nx = int(LX/hh)
ny = int(LY/hh)

mesh = RectangleMesh(Point(0, 0), Point(LX, LY), nx, ny, 'crossed')


# Boundary subdomains ===========================================
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)
bottom.mark(boundaries, 1)
top.mark(boundaries, 3)
# Note: Right (2) and Left (4) boundaries are not marked - they are periodic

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
