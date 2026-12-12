"""Closed-loop checks of Section 3.2 (property (iv)) for the static control laws (NumPy only).

  python stability_check.py          # about 30 s

1. L = largest positive slope dQ/dT of Q(T, P) = Qgen(Phi(pi(T, P) P)) over T in [T_amb, 420 K], P in [0.2, 1] P_rated
   (a numerical estimate on a grid, not a certified bound).  Expected: PI-ABC 0, fuzzy about 0.126 W/K.
2. Two closed-loop runs with the fuzzy controller, same power profile, initial temperatures 293.15 K and 350 K, UA = 2.5 W/K:
   their difference after 300 s and 600 s.
"""
import numpy as np
from controller_demo import *

def Q_of(a, p): return qgen(phi(a * p * PRATED))
def slope_max(Q, nT=3000, nP=41):
    Ts = np.linspace(TAMB, 420.0, nT); best = 0.0
    for p in np.linspace(0.2, 1.0, nP):
        q = np.array([Q(T, p) for T in Ts]); best = max(best, float((np.diff(q) / np.diff(Ts)).max()))
    return best

if __name__ == '__main__':
    psi = load('fuzzy_psi_domain_randomized.json')['psi']; pi = load('pi_parameters.json')
    L_fz = slope_max(lambda T, p: Q_of(fuzzy((TLIM - T) / (TLIM - TAMB), p, psi), p))
    print(f'L fuzzy (domain-randomized)     = {L_fz:.4f} W/K   -> contraction rate >= (UA - L)/C_th')
    for k in ('single', 'DR'):
        L_pi = slope_max(lambda T, p: Q_of(pi_abc(T, pi[k]['Kp'], pi[k]['T_setpoint']), p))
        print(f'L PI-ABC ({k:6s})              = {L_pi:.4f} W/K')
    rng = np.random.default_rng(0); n = 240
    prof = np.clip(0.6 + 0.25 * np.sin(2 * np.pi * np.arange(n) * 5 / 400) + 0.06 * rng.normal(size=n), 0.2, 1.0)
    def run(T0, UA):
        T, out = T0, []
        for p in prof:
            Q = Q_of(fuzzy((TLIM - T) / (TLIM - TAMB), p, psi), p)
            for _ in range(5): T += (Q - UA * (T - TAMB)) / CTH
            out.append(T)
        return np.array(out)
    d = np.abs(run(293.15, 2.5) - run(350.0, 2.5))
    print(f'two initial temperatures, UA = 2.5: |dT| after 300 s = {d[59]:.2e} K, after 600 s = {d[119]:.2e} K')
