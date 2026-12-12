"""Minimal numpy MLP with manual forward/backward and Adam optimizer."""
import numpy as np

def relu(x): return np.maximum(x, 0.0)
def drelu(x): return (x > 0).astype(x.dtype)
def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

class Adam:
    def __init__(self, params, lr):
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8

    def step(self, params, grads, clip=5.0):
        self.t += 1
        if clip is not None:
            gnorm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if gnorm > clip:
                scale = clip / (gnorm + 1e-8)
                grads = [g * scale for g in grads]
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class MLP:
    """2 hidden layers, ReLU, linear or sigmoid output."""
    def __init__(self, in_dim, hidden, out_dim, out_act="linear", lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        def init(fan_in, fan_out):
            s = np.sqrt(2.0 / fan_in)
            return rng.normal(0, s, size=(fan_in, fan_out))
        self.W1 = init(in_dim, hidden); self.b1 = np.zeros(hidden)
        self.W2 = init(hidden, hidden); self.b2 = np.zeros(hidden)
        self.W3 = init(hidden, out_dim) * 0.1; self.b3 = np.zeros(out_dim)
        self.out_act = out_act
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.opt = Adam(self.params, lr)

    def forward(self, x, cache=False):
        z1 = x @ self.W1 + self.b1; a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2; a2 = relu(z2)
        z3 = a2 @ self.W3 + self.b3
        if self.out_act == "sigmoid":
            out = sigmoid(z3)
        else:
            out = z3
        if cache:
            return out, (x, z1, a1, z2, a2, z3)
        return out

    def backward(self, cache, dout):
        x, z1, a1, z2, a2, z3 = cache
        n = x.shape[0]
        if self.out_act == "sigmoid":
            s = sigmoid(z3)
            dz3 = dout * s * (1 - s)
        else:
            dz3 = dout
        dW3 = a2.T @ dz3 / n
        db3 = dz3.mean(axis=0)
        da2 = dz3 @ self.W3.T
        dz2 = da2 * drelu(z2)
        dW2 = a1.T @ dz2 / n
        db2 = dz2.mean(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * drelu(z1)
        dW1 = x.T @ dz1 / n
        db1 = dz1.mean(axis=0)
        grads = [dW1, db1, dW2, db2, dW3, db3]
        dx = dz1 @ self.W1.T
        return grads, dx

    def apply(self, grads):
        self.opt.step(self.params, grads)

    def copy_from(self, other, tau=None):
        if tau is None:
            for p, op in zip(self.params, other.params):
                p[...] = op
        else:
            for p, op in zip(self.params, other.params):
                p[...] = tau * op + (1 - tau) * p
