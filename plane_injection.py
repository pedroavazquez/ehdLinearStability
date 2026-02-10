#!/usr/bin/env python
import sys, math
import numpy as np
import scipy as sp

''' Module for computing the profiles of electric charge and field
in the planar injection problem
'''

def fC( x, C):
  return (x*x/(3.*C))*((1.+2.*C/x)**1.5-1)-1

def dfC( x, C):
  return -np.sqrt(1.+2.*C/x)+ 2.*x*((1.+2.*C/x)**1.5-1)/(3.*C)

def electric_field_on_injector( C ) :
  'Compute the electric field on the injector fo C'

  if C<0.5:
    ee0 = 1.0
  elif C<=3.0:
    ee0 = 8.*C/9.
  else:
    ee0 = 0.01

  ee = ee0
  tol = 1.E-5
  error = 2*tol
  while ( error>=tol ):
    de = -fC(ee,C)/dfC(ee,C)
    error = np.abs(de/ee)
    ee += de

  return ee

def Q0( C, e0, y):
  '''Compute the charge at positions in y

  INPUT
    C   : injection_parameter
    e0  : electric field at the injector
    y   : list of values of y
    '''

  return 1.0/np.sqrt(1.+2.*C*y/e0)

def dQ0( C, e0, y):
  '''Compute the derivative of Q0 at positions in y

  INPUT
    C   : injection_parameter
    e0  : electric field at the injector
    y   : list of values of y
    '''

  return -(C/e0)*np.power((1+2.*C*y/e0),-1.5)

def E0( C, e0, y):
  '''Compute the field at positions in y

  INPUT
    C   : injection_parameter
    e0  : electric field at the injector
    y   : list of values of y
    '''

  return e0*np.sqrt(1.+2.*C*y/e0)

def profiles( C ):
  '''Compute the profiles of charge and electric field for C

  INPUT
    C   : injection_parameter
  OUTPUT
    y   ; list of values of y
    q   : charge at the points in y
    E   : field at the points in y
    '''

  Es = electric_field_on_injector(C)
  y = np.arange(0,1,0.001)
  q_profile = Q0(C, Es, y)
  dq_profile = dQ0(C, Es, y)
  E_profile = E0(C, Es, y)
  return y, q_profile, E_profile, dq_profile



