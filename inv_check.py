import pickle, numpy as np
from studyB import registry
from env import T_LIM, P_RATED
from physics import StackParams, stack_power, solve_current_for_power, heat_gen, h2_mass_rate
T_AMB = 293.15
def Q_of(a, P):
    p = StackParams(6.0)
    I = solve_current_for_power(a * P, p)
    _, V = stack_power(I, p)
    return float(heat_gen(I, V, p)), I
def ua_inv(ctrl, kind):
    worst = 0.0; worstP = None
    for pn in np.linspace(0.2, 1.0, 81):
        P = pn * P_RATED
        h2n = 0.5
        for _ in range(6):
            obs = np.array([pn, 1.0, h2n])
            a = ctrl.act(obs, noise=0.0) if kind == "agent" else ctrl.act(obs, T_actual=T_LIM)
            Q, I = Q_of(a, P)
            h2n = h2_mass_rate(I, StackParams(6.0)) / 0.016
        if Q > worst: worst, worstP = Q, pn
    return worst / (T_LIM - T_AMB), worstP
if __name__ == "__main__":
    R = registry(); out = {}
    for nm, L in R.items():
        if nm in ("Naive MPPT", "PI (original)"): continue
        vals = []
        for c, k in L:
            if hasattr(c, 'integral'): c.integral = 0.0
            vals.append(ua_inv(c, k)[0])
        out[nm] = vals; print(nm, [round(v, 2) for v in vals])
    pickle.dump(out, open("inv_check.pkl", "wb"))
