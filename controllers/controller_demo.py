"""Standalone evaluation of every tuned controller (NumPy only; reads the JSON files in this folder).

Usage:  python controller_demo.py            # examples + a short closed-loop run
        from controller_demo import fuzzy, pi_abc, drl   # use the maps directly

Plant (Section 3 of the paper): 20 cells x 100 cm2, Eqs. (1)-(3); control step 5 s (5 Euler sub-steps).
"""
import json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
NS, A, VREV, VACT, I0, RAREA, VTN, ETA, MH2, F = 20, 100.0, 1.229, 0.10, 1e-3, 0.20, 1.48, 0.95, 2.016, 96485.0
CTH, TAMB, TLIM, PRATED, IMAX = 1200.0, 293.15, 353.15, 3300.0, 80.0

def vcell(I):
    i = max(I, 0.0) / A
    return VREV + VACT * np.log(max(i, 1e-4) / I0 + 1.0) + RAREA * i
def phi(Ptarget):                       # stack current from the power balance, Eq. (4)
    if Ptarget <= 0: return 0.0
    if Ptarget >= NS * vcell(IMAX) * IMAX: return IMAX
    lo, hi = 0.0, IMAX
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if NS * vcell(mid) * mid < Ptarget else (lo, mid)
    return 0.5 * (lo + hi)
def qgen(I): return max(NS * I * (vcell(I) - VTN), 0.0)
def mdot(I): return NS * I / (2 * F) * ETA * MH2

# ---- controllers -----------------------------------------------------------------------
def fuzzy(m, p, psi):                   # Eqs. (13)-(14); psi = decision vector (21 numbers)
    psi = np.asarray(psi, float)
    nu1, s1, nu2, s2 = psi[0:3], np.abs(psi[3:6]) + 0.05, psi[6:9], np.abs(psi[9:12]) + 0.05
    a = (1.0 / (1.0 + np.exp(-psi[12:21]))).reshape(3, 3)
    m = float(np.clip(m, -0.5, 1.5)); p = float(np.clip(p, 0.0, 1.0))
    mu1 = np.exp(-0.5 * ((m - nu1) / s1) ** 2); mu2 = np.exp(-0.5 * ((p - nu2) / s2) ** 2)
    w = np.outer(mu1, mu2); return float((w * a).sum() / w.sum())
def pi_abc(T, Kp, Tsp, Ki=0.0, integ=0.0):   # Eq. (17) with the (zero) integral term
    e = max(0.0, T - Tsp); return float(np.clip(1.0 - Kp * e - Ki * integ, 0.0, 1.0))
def drl(obs, W):                        # actor of Section 4.1: sig(W3 relu(W2 relu(W1 s + b1) + b2) + b3)
    h = np.maximum(np.asarray(obs) @ np.array(W['W1']) + np.array(W['b1']), 0)
    h = np.maximum(h @ np.array(W['W2']) + np.array(W['b2']), 0)
    return float(1 / (1 + np.exp(-(h @ np.array(W['W3']) + np.array(W['b3']))[0])))

def load(name): return json.load(open(os.path.join(D, name)))
def episode(policy, UA, seed=0, n=240):  # sinusoidal + OU-like power profile, 1200 s
    rng = np.random.default_rng(seed); T, md, y, Tmax, viol = TAMB, 0.0, 0.0, TAMB, 0; ou = 0.0
    for k in range(n):
        ou += 0.15 * (0 - ou) * 5 + 0.06 * rng.normal() * np.sqrt(5)
        p = float(np.clip(0.6 + 0.25 * np.sin(2 * np.pi * k * 5 / 400) + ou, 0.2, 1.0))
        a = policy(T, p, md); I = phi(a * p * PRATED); Q = qgen(I); md = mdot(I)
        for _ in range(5): T += (Q - UA * (T - TAMB)) / CTH * 1.0
        y += md * 5; Tmax = max(Tmax, T); viol += T > TLIM
    return y, Tmax, viol / n

if __name__ == '__main__':
    psi = load('fuzzy_psi_domain_randomized.json')['psi']
    print('psi* =', [round(x, 3) for x in psi])
    for m, p in [(0.0, 0.8), (0.05, 0.8), (0.1, 0.8), (0.3, 0.8)]:
        print(f'fuzzy: m={m}, p={p}  ->  a = {fuzzy(m, p, psi):.3f}')
    pi = load('pi_parameters.json'); dr = pi['DR']; print('PI-ABC (domain-randomized):', dr)
    pols = {'fuzzy-DR': lambda T, p, md: fuzzy((TLIM - T) / (TLIM - TAMB), p, psi),
            'PI-ABC-DR': lambda T, p, md: pi_abc(T, dr['Kp'], dr['T_setpoint'])}
    W = load('drl_actors/agent_relu_seed0_n400.json')
    pols['DRL-ReLU seed 0'] = lambda T, p, md: drl([p, (T - TAMB) / (TLIM - TAMB), md / 0.016], W)
    print('\nOne 1200 s profile (seed 0), illustrative: yield [g], max T [K], violation fraction')
    for UA in (6.0, 2.5):
        for k, f in pols.items():
            y, Tm, v = episode(f, UA); print(f'  UA={UA}  {k:30s} {y:6.2f}  {Tm:7.2f}  {v:.3f}')
