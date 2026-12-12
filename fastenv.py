"""Drop-in faster PEMEnv: replaces the per-step bisection by table interpolation of I(P)."""
import numpy as np
import physics
from env import PEMEnv, T_LIM
from physics import StackParams, stack_power, heat_gen, h2_mass_rate, step_thermal

_p0 = StackParams(UA=1.0)
_I = np.linspace(0.0, _p0.I_max, 40001)
_P, _V = stack_power(_I, _p0)
_Pmax = _P[-1]

class FastPEMEnv(PEMEnv):
    def step(self, action):
        a = float(np.clip(action, 0.0, 1.0))
        P_av = self.P_avail[self.k]
        P_target = a * P_av
        I = _I[-1] if P_target >= _Pmax else float(np.interp(P_target, _P, _I)) if P_target > 0 else 0.0
        Vs = float(np.interp(I, _I, _V))
        Q = max(Vs * I - self.p.n_s * self.p.V_tn * I, 0.0)
        T = self.T
        for _ in range(self.substeps):
            T = T + (Q - self.p.UA * (T - self.p.T_amb)) / self.p.Cth * self.sub_dt
        h2 = h2_mass_rate(I, self.p)
        reward, r_prod, cost = self._reward(T, h2)
        self.T = T; self.h2rate = h2; self.I_prev = I; self.k += 1
        done = self.k >= self.n_steps
        info = {"I": I, "T": T, "h2rate": h2, "P_avail": P_av, "violation": T > T_LIM,
                "r_prod": r_prod, "cost": cost}
        return self._obs(), reward, done, info
