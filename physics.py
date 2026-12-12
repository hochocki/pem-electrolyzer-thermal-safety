"""
PEM Electrolyzer physical model — realistic parameters (Carmo et al. 2013 range).
Stack: n_s cells, active area A_cell, polarization curve with ohmic + activation terms.
"""
import numpy as np

F = 96485.0      # Faraday constant, C/mol
M_H2 = 2.016      # g/mol

class StackParams:
    def __init__(self, UA):
        self.n_s = 20                 # number of cells
        self.A_cell = 100.0           # cm^2 active area
        self.V_rev0 = 1.229           # V, reversible voltage
        self.V_tn = 1.48              # V, thermoneutral voltage
        self.R_area = 0.20            # Ohm*cm^2, area-specific resistance (membrane+contact)
        self.V_act = 0.10             # V, Tafel-like activation coefficient
        self.i0 = 1e-3                # A/cm^2, reference exchange current density
        self.i_min = 1e-4             # A/cm^2, floor to avoid log(0)
        self.eta_far = 0.95           # Faradaic efficiency
        self.Cth = 1200.0             # J/K, lumped thermal mass of a compact lab-scale stack
        self.UA = UA                  # W/K, heat transfer coefficient to coolant/ambient
        self.T_amb = 293.15           # K
        self.I_max = 80.0             # A, physical current ceiling


def cell_voltage(I, p: StackParams):
    """Polarization curve: cell voltage as function of stack current I (A)."""
    i = np.clip(I, 0.0, None) / p.A_cell           # current density A/cm^2
    i_eff = np.maximum(i, p.i_min)
    v_act = p.V_act * np.log(i_eff / p.i0 + 1.0)
    v_ohm = p.R_area * i
    v_cell = p.V_rev0 + v_act + v_ohm
    return v_cell


def stack_power(I, p: StackParams):
    v_cell = cell_voltage(I, p)
    V_stack = p.n_s * v_cell
    return V_stack * I, V_stack


def solve_current_for_power(P_target, p: StackParams, I_guess=1.0):
    """Solve V_stack(I)*I = P_target for I via bisection (monotonic increasing)."""
    if P_target <= 0:
        return 0.0
    lo, hi = 0.0, p.I_max
    # ensure hi bracket is enough
    P_hi, _ = stack_power(hi, p)
    if P_target >= P_hi:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        P_mid, _ = stack_power(mid, p)
        if P_mid < P_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def heat_gen(I, V_stack, p: StackParams):
    """Waste heat = electrical power in excess of thermoneutral (chemical) power."""
    Q = V_stack * I - p.n_s * p.V_tn * I
    return np.maximum(Q, 0.0)


def h2_mass_rate(I, p: StackParams):
    """g/s of H2 produced (Faraday's law)."""
    mol_rate = p.n_s * I / (2 * F) * p.eta_far
    return mol_rate * M_H2


def step_thermal(T, Q_gen, p: StackParams, dt):
    """Explicit Euler sub-stepped integration of dT/dt = (Q_gen - UA*(T-Tamb))/Cth."""
    Q_loss = p.UA * (T - p.T_amb)
    dT = (Q_gen - Q_loss) / p.Cth * dt
    return T + dT
