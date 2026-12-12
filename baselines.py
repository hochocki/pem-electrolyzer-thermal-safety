"""Two baseline controllers for comparison against the DRL agent.

1. NaiveMPPT: always tries to draw 100% of available renewable power -
   the thermally-blind legacy behaviour (this is the 'unsafe baseline').
2. TunedPI: a genuine temperature-feedback PI controller that throttles
   the power-draw fraction as the stack approaches the safety limit.
"""
import numpy as np
from env import T_LIM

class NaiveMPPT:
    def __init__(self):
        pass
    def reset(self):
        pass
    def act(self, obs, T_actual=None):
        return 1.0


class TunedPI:
    def __init__(self, Kp=0.15, Ki=0.01, T_setpoint=348.15, dt=5.0):
        self.Kp, self.Ki = Kp, Ki
        self.T_sp = T_setpoint
        self.dt = dt
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def act(self, obs, T_actual):
        e = max(0.0, T_actual - self.T_sp)
        self.integral += e * self.dt
        self.integral = min(self.integral, 500.0)   # anti-windup clamp
        correction = self.Kp * e + self.Ki * self.integral
        a = 1.0 - correction
        return float(np.clip(a, 0.0, 1.0))
