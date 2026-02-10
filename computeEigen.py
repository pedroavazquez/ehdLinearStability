"""
  Compute eigen values for Benard problem

  Velocity and temperature are approximated with CG2
  Pressure is approximated with CG1
"""

#import matplotlib
#matplotlib.use('Agg')
from dolfin import *
import sys
import time as tt
import numpy as np
from plane_injection import *
import scipy.interpolate as interp
import matplotlib.pyplot as plt
import pylab as pyl
from mpl_toolkits.mplot3d import Axes3D

def computeStreamFunction(u):
  """
  Compute the stream function from a Fenics vector function

  INPUT
    u: Vector Function

  OUTPUT
    psi: stream function (scalar Fenics function)
    """

  def psi_boundary(x,on_boundary):
    return on_boundary

  V = FunctionSpace(u.function_space().mesh(),"CG",u.function_space().ufl_element().degree())
  # Define variational problem
  psi = TrialFunction(V)
  q = TestFunction(V)
  a = dot(nabla_grad(psi), nabla_grad(q))*dx
  L = dot(u[1].dx(0) - u[0].dx(1), q)*dx
  # Define boundary condition
  g = Constant(0)
  bc = DirichletBC(V, g, psi_boundary)
  # Compute solution
  psi = Function(V)
  solve(a == L, psi, bc)
  return psi

def buildInterpolantScalar(psi, LX, LY, nx):
  """
  Build a n interpolant for a Fenics scalar function

  INPUT
    psi : scalar function
    LX  : size of X
    LY  : size of Y
    nx  : number of intervals along each dimension

  OUTPUT
    the interpolant
    """
  x = np.arange(0,LX,LX/nx)
  y = np.arange(0,LY,LY/nx)
  xmesh,ymesh = np.meshgrid(x,y)
  zmesh = xmesh
  for i in range(len(x)):
    for j in range(len(y)):
      zmesh[j][i] = psi(xmesh[j][i],ymesh[j][i])
  return interp.RectBivariateSpline(x, y, zmesh)

def contourPlotPsi( psi, nlevels, LX, LY, name_file):
  """
  Save a contour plot of a stream function 

  INPUT
    psi         : stream function
    nlevels     : number of levels
    LX          : X size
    LY          : Y size
    name_file   : name of the file
    """

  # build an interpolant
  psiInt = buildInterpolantScalar(psi, LX, LY, 1000)

  # build the 
  x = np.arange(0,LX,LX/100)
  y = np.arange(0,LY,LY/100)
  xmesh,ymesh = np.meshgrid(x,y)
  zmesh = psiInt(x,y)
  #plt.contour(xmesh,ymesh,psiInt(x,y))
  fig = plt.figure()
  plt.ioff()
  #ax = Axes3D(fig)
  #ax.plot_surface(xmesh,ymesh,zmesh)
  plt.xlabel('X')
  plt.ylabel('Y')
  plt.contour(xmesh, ymesh, zmesh,nlevels)
  plt.savefig(name_file)
  #plt.show()

#**************************************************************
#       computeEigenAll
#**************************************************************


def computeEigenAll(Cinj, mesh, boundaries, nev, order_u, order_p, order_phi, order_q, slip=True):
  """
  Compute nev eigenvalues and eigenfunctions 
 
  INPUT
    Cinj : injection parameter
    mesh : computational mesh
    boundaries: boundaries with index to impose boundary conditions
    nev : number of eigenvalues to be computed
    order_u : order of the finite element for velocity
    order_p : order of the finite element for pressure
    order_phi : order of the finite element for electric potential
    order_q   : order of the finite element for electric charge
    slip  : 1-> slip bc, 0-> noslip

  OUTPUT
    eigval  : eigenvalue
    eigU    : eigenfunction for velocity
    eigP    : eigenfunction for pressure
    eigPhi  : eigenfunction for electric potential
    eigQ    : eigenfunction for electric charge
  """

  # Test for PETSc and SLEPc
  if not has_linear_algebra_backend("PETSc"):
      print ("DOLFIN has not been configured with PETSc. Exiting.")
      exit()

  if not has_slepc():
      print ("DOLFIN has not been configured with SLEPc. Exiting.")
      exit()



  # New meausures for the boundary subdomains
  dss = ds(subdomain_data=boundaries)

  # Vector Space ==================================================
  VELE = VectorElement("CG", mesh.ufl_cell(),order_u)
  PELE = FiniteElement("CG", mesh.ufl_cell(),order_p)
  PHIELE = FiniteElement("CG", mesh.ufl_cell(),order_phi)
  QELE = FiniteElement("CG", mesh.ufl_cell(),order_q)
  Xh = FunctionSpace(mesh,MixedElement((VELE,PELE,PHIELE,QELE)))

  # Test and Trial functions =======================================
  (ut,pt,phit,qt) = TestFunctions(Xh)
  (u,p,phi,q)    = TrialFunctions(Xh)
  #w = TrialFunction(Xh); (u,p,phi)    = (as_vector((w[0],w[1])),w[2],w[3])

  # Boundary conditions ============================================

  # Velocity 
  bcuB = DirichletBC(Xh.sub(0), Constant((0.0,0.0)), boundaries, 1)
  bcuR = DirichletBC(Xh.sub(0), Constant((0.0,0.0)), boundaries, 2)
  bcuT = DirichletBC(Xh.sub(0), Constant((0.0,0.0)), boundaries, 3)
  bcuL = DirichletBC(Xh.sub(0), Constant((0.0,0.0)), boundaries, 4)
  bcuRslip = DirichletBC(Xh.sub(0).sub(0), Constant(0.0), boundaries, 2)
  bcuLslip = DirichletBC(Xh.sub(0).sub(0), Constant(0.0), boundaries, 4)

  # Electric potential
  bcPhiB = DirichletBC(Xh.sub(2), Constant(0.0), boundaries, 1)
  bcPhiT = DirichletBC(Xh.sub(2), Constant(0.0), boundaries, 3)

  # Charge
  bcQB = DirichletBC(Xh.sub(3), Constant(0.0), boundaries, 1)

  # No Slip
  bcuNoSlip= [bcuB,bcuT,bcuR,bcuL,bcPhiT,bcPhiB,bcQB]

  #Slip
  bcuSlip = [bcuB,bcuT,bcuRslip,bcuLslip,bcPhiT,bcPhiB,bcQB]

  # Expressions ======================================================
  Es = electric_field_on_injector(Cinj);
  Q0e  = Expression("1./sqrt(1.+2.*C*x[1]/Es)",C=Cinj,Es=Es, degree=2)
  dQ0e = Expression("-(C/Es)*pow((1.+2.*C*x[1]/Es),-1.5)",C=Cinj,Es=Es, degree=2)
  GQ0e = Expression(("0.","-(C/Es)*pow((1.+2.*C*x[1]/Es),-1.5)"),C=Cinj,Es=Es, degree=2)
  E0e  = Expression(("0.","Es*sqrt(1.+2.*C*x[1]/Es)"),C=Cinj,Es=Es, degree=2)

  # Forms ============================================================
  h = CellDiameter(mesh)
  n = FacetNormal(mesh)

  D  = lambda u: sym(grad(u))
  delta_p = Constant(0.25/3.)*h*h
  #delta_p = Constant(1.e-6)*h*h
  

  a = inner(2*D(u), D(ut))*dx -  inner(p, div(ut))*dx - inner(pt, div(u))*dx 
  

  # Navier Stokes 
  #a  =  (inner(grad(ut),grad(u)) - p*div(ut) )*dx
  # Continuity
  #a +=  (pt*div(u) - 1.e-5*pt*p)*dx 
  a +=  (- 1.e-5*pt*p)*dx 
  #a += -delta_p*inner(grad(pt), grad(p))*dx
  
  # Poisson
  a +=  (inner(grad(phit),grad(phi)) - Constant(Cinj)*phit*q)*dx 
  # Electric charge
  a +=  (q*dot(E0e,grad(qt)) - Q0e*dot(grad(phi),grad(qt)) + Q0e*dot(u,grad(qt)))*dx  \
    - (qt*q*E0e[1])*dss(3) + (qt*Q0e*dot(grad(phi),n))*ds(2) \
    + (qt*Q0e*dot(grad(phi),n))*ds(3) + (qt*Q0e*dot(grad(phi),n))*ds(4)

  b = Constant(Cinj)*inner(ut,q*E0e - Q0e*grad(phi))*dx
  #b += -Constant(Cinj)*delta_p*inner(grad(pt), q*E0e - Q0e*grad(phi))*dx

  # Matrix assembling ==============================================

  A = PETScMatrix()
  assemble(a,tensor=A)
  if slip:
    for bc in bcuSlip: bc.apply(A)
  else:
    for bc in bcuNoSlip: bc.apply(A)

  B = PETScMatrix()
  assemble(b,tensor=B)

  # Eigensolver computation ========================================

  # Set a timer to compute the solution time
  #timer = Timer("description")
  #timer.start()

  eigensolver = SLEPcEigenSolver(A,B)
  eigensolver.parameters["spectral_transform"] = "shift-and-invert"
  eigensolver.parameters["spectral_shift"] = 0.
  #eigensolver.parameters["spectrum"] = "smallest real"
  #eigensolver.parameters["spectrum"] = "smallest magnitude"
  eigensolver.parameters["spectrum"] = "target real"
  #eigensolver.parameters["solver"] = "lapack"
  eigensolver.parameters["solver"] = "krylov-schur"
  #eigensolver.parameters["solver"] = "arpack"
  #eigensolver.parameters["solver"] = "arnoldi"
  eigensolver.solve(nev)
  nconv = eigensolver.get_number_converged()
  #print('Number converged : ', nconv)

  #timer.stop()
  #if MPI.rank(mesh.mpi_comm()) is 0:
  #    print("  Time :", timer.elapsed())

  #if nconv == 0: sys.exit(1)
  #
  eigval = []
  eigU   = []
  eigP   = []
  eigPhi = []
  eigQ   = []
  
  ind = []

  for i in range(nev):
    r, c, rx, cx = eigensolver.get_eigenpair(i)
    w = Function(Xh)
    w.vector()[:] = rx
    u, p, phi, q = w.split(deepcopy=True)
    eigval.append(r)
    print(r, c)
    eigU.append(u)
    eigP.append(p)
    eigPhi.append(phi)
    eigQ.append(q)

    
  #r, c, rx, cx = eigensolver.get_eigenpair(indEigen)
  #w.vector()[:] = rx
  #(u, p, phi, q) = (as_vector((w[0],w[1])),w[2],w[3],w[4])
  #title = "Mode " + str(i) + " Vel"
  #plot(u,interactive=True, title=title)
  #title = "Mode " + str(i) + " T"
  #th_w = plot(th,interactive=True, title=title)
  #th_w.elevate(90)
  #th_w.plot()

  return eigval, eigU, eigP, eigPhi, eigQ

#**************************************************************
  # end of computeEigenAll
#**************************************************************

