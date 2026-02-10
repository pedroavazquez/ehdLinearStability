#!/usr/bin/python

"""
  Compute eigen values for EHD injection problem between parallel plates
  Computes for only one value of LX
  Uses symmetry of noslip boundary conditions on the lateral walls
  Can plot graphics in xdmf format (parallel)

"""
import matplotlib.pyplot as plt
from dolfin import *
import sys,math,os
import time as tt
import numpy as np
from computeEigen import *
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
parser.add_argument("--LX", dest="LX", help = "Horizontal length (def=0.5)", type=float, default = 0.5)
parser.add_argument("--LY", dest="LY", help = "Vertical length (def=1.0)", type=float, default = 1.0)
parser.add_argument("--nev", dest="nev", help = "Number of eigenvalues (def=1)", type=int, default =1)
parser.add_argument("--hh", dest="hh", help = "cell size (def=0.01)", type=float, default =0.01)
parser.add_argument("--ou", dest="ou", help = "Order of velocity element (def=2)", type=int, default =2)
parser.add_argument("--op", dest="op", help = "Order of pressure element (def=1)", type=int, default =1)
parser.add_argument("--ophi", dest="ophi", help = "Order of electric element (def=2)", type=int, default =2)
parser.add_argument("--oq", dest="oq", help = "Order of charge element (def=1)", type=int, default =1)
parser.add_argument("--logLevel", dest="logLevel", help = "Verbosity: 1 high (def=20)", type=int, default =20)
parser.add_argument("--slip", dest="slip", help = "1-> symmetry  0->noslip (def=1)", type=int, default =1)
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
slip = args.slip
savePlot = args.savePlot
saveInd = args.saveInd
outdir = args.outdir

# level of verbosity
set_log_level(logLevel)

mpi_comm = MPI.comm_world
myRank = MPI.rank(mpi_comm)
mySize = MPI.size(mpi_comm)

# Verify slip or no-slip boundary conditions
if slip:
    slipMine = True
else:
    slipMine = False

# Create output directory if it doesn't exist
if myRank == 0:
    if not os.path.exists(outdir):
        os.makedirs(outdir)
MPI.barrier(mpi_comm)

# Name of the output file
file_name = os.path.join(outdir, "C-{:05.2f}-LX-{:06.4f}-hh-{:06.4f}.dat".format(Cinj, LX, hh))

# Compute electric field on injector
Es = electric_field_on_injector( Cinj)

if myRank == 0:
    fout = open(file_name,"w")
    fout.write("# Cinj       : {:f}\n".format(Cinj))
    fout.write("# LX        : {:f}\n".format(LX))
    fout.write("# nev        : {:d}\n".format(nev))
    fout.write("# hh         : {:f}\n".format(hh))
    fout.write("# \n")
    line = "# 1:LX"
    for ii in range(nev):
        line += "  {:2d}:T{:02d}".format(ii+2, ii+1)
    line += "\n"
    fout.write(line)

#
#    # Print information to screen
#    if MPI.rank(mesh.mpi_comm()) is 0:
#        print("=========================================")
#        print("Cinj       : ", Cinj)
#        print("LX         : ", LX)
#        print("nev        : ", nev)
#        print("output file: ", file_name)
#        print("=========================================")
#        print("")
#

# Boundary conditions ==============================================
class Top(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[1] - LY) < DOLFIN_EPS and on_boundary)
class Bottom(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[1] ) < DOLFIN_EPS and on_boundary)
class Right(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[0] - LX) < DOLFIN_EPS and on_boundary)
class Left(SubDomain):
  def inside(self, x, on_boundary):
      return bool(abs(x[0] ) < DOLFIN_EPS and on_boundary)

top    = Top()
bottom = Bottom()
right  = Right()
left   = Left()

# Mesh ==========================================================


# number of intervals on each direction
nx = int(LX/hh)
ny = int(LY/hh)

mesh = RectangleMesh(Point(0, 0), Point(LX, LY), nx, ny, 'crossed')

#plot(mesh); plt.show()


# Boundary subdomains ===========================================
boundaries = MeshFunction("size_t",mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)
bottom.mark(boundaries,1)
top.mark(boundaries,3)
right.mark(boundaries,2)
left.mark(boundaries,4)

# Compute eigenvalues ============================================
time0 = tt.perf_counter()
eigval, eigU, eigP, eigPhi, eigQ = computeEigenAll(Cinj, mesh, boundaries, nev,\
      order_u, order_p, order_phi, order_q, slipMine)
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
    file_plot = os.path.join(outdir, "C-{:05.2f}-LX-{:06.4f}-hh-{:06.4f}.xdmf".format(Cinj, LX, hh))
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

    #psi = computeStreamFunction(eigU[ind])
    #plot(psi)
    #plt.show()
    #plot(eigP[ind])
    #plt.show()
    #plot(eigPhi[ind])
    #plt.show()
    #plot(eigQ[ind])
    #plt.show()
    ##contourPlotPsi( psi, 20, LX, LY, "psi.png")


if myRank == 0:
    fout.close()
