import warnings
import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from tools import Config

def foodweb_1stage(t, vars, cg):
    J, A, H, U = vars
    fiH = (cg.aH * H)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    fiU = (cg.aU * U)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    dJdt = cg.e * (fiH + fiU) * A - cg.theta * J - cg.muJ * J
    dAdt = cg.theta * J - cg.muA * A
    dHdt = (cg.rH * (1 - H/cg.K) - cg.muH) * H - fiH * A
    dUdt = - cg.nu * U - fiU * A
    return [dJdt, dAdt, dHdt, dUdt]

def foodweb_3stage(t, vars, cg):
    J1, J2, J3, A, H, U = vars
    fiH = (cg.aH * H)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    fiU = (cg.aU * U)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    dJ1dt = cg.e * (fiH + fiU) * A - cg.theta * J1 - cg.muJ * J1
    dJ2dt = cg.theta * J1 - cg.muJ * J2 - cg.theta * J2
    dJ3dt = cg.theta * J2 - cg.muJ * J3 - cg.theta * J3
    dAdt = cg.theta * J3 - cg.muA * A
    dHdt = (cg.rH * (1 - H/cg.K) - cg.muH) * H - fiH * A
    dUdt = - cg.nu * U - fiU * A
    return [dJ1dt, dJ2dt, dJ3dt, dAdt, dHdt, dUdt]

def foodweb_10stage(t, vars, cg):
    J1, J2, J3, J4, J5, J6, J7, J8, J9, J10, A, H, U = vars
    fiH = (cg.aH * H)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    fiU = (cg.aU * U)/(1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U)
    dJ1dt = cg.e * (fiH + fiU) * A - cg.theta * J1 - cg.muJ * J1
    dJ2dt = cg.theta * J1 - cg.muJ * J2 - cg.theta * J2
    dJ3dt = cg.theta * J2 - cg.muJ * J3 - cg.theta * J3
    dJ4dt = cg.theta * J3 - cg.muJ * J4 - cg.theta * J4
    dJ5dt = cg.theta * J4 - cg.muJ * J5 - cg.theta * J5
    dJ6dt = cg.theta * J5 - cg.muJ * J6 - cg.theta * J6
    dJ7dt = cg.theta * J6 - cg.muJ * J7 - cg.theta * J7
    dJ8dt = cg.theta * J7 - cg.muJ * J8 - cg.theta * J8
    dJ9dt = cg.theta * J8 - cg.muJ * J9 - cg.theta * J9
    dJ10dt = cg.theta * J9 - cg.muJ * J10 - cg.theta * J10
    dAdt = cg.theta * J10 - cg.muA * A
    dHdt = (cg.rH * (1 - H/cg.K) - cg.muH) * H - fiH * A
    dUdt = - cg.nu * U - fiU * A
    return [dJ1dt, dJ2dt, dJ3dt, dJ4dt, dJ5dt, dJ6dt, dJ7dt, dJ8dt, dJ9dt, dJ10dt, dAdt, dHdt, dUdt]



def foodweb_jacobian(vars, cg):
    J, A, H, U = vars
    D = 1 + cg.aH * cg.Th * H + cg.aU * cg.Th * cg.pt * U
    jacob = [
        [-cg.theta - cg.muJ,
         (cg.e * (cg.aH * H + cg.aU * U))/D,
         (A * cg.e * (cg.aH + cg.aH * cg.aU * (-1 + cg.pt) * cg.Th * U))/D**2,
         (A * cg.aU * cg.e * (1 - cg.aH * H * (-1 + cg.pt) * cg.Th))/D**2],
        [cg.theta, -cg.muA, 0, 0],
        [0,
         -(cg.aH * H)/D,
         cg.rH - (A * (cg.aH + cg.aH * cg.aU * cg.pt * cg.Th * U))/D**2 - (2 * H * cg.rH)/cg.K - cg.muH,
         (A * cg.aH * cg.aU * H * cg.pt * cg.Th)/D**2],
        [0,
         -(cg.aU * U)/D,
         (A * cg.aH * cg.aU * cg.Th * U)/D**2,
         -(A * (cg.aU + cg.aH * cg.aU * H * cg.Th))/D**2 - cg.nu]
    ]
    return np.array(jacob)

