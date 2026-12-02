"""E6: dedicated 'scatter-judging' reservoir B observes the FORCE sine generator A,
estimates spectral scatter S and its time derivative dS/dt, and adjusts A (PD-like).

  A : FORCE-trained chaotic net producing a sine (same as force_scatter.py), trained noise-free, w frozen.
  B : separate ESN driven by A's output z(t); ridge readout trained (open loop, A under varied noise)
      to predict causal short-time scatter S(t) of the last WIN_MS of z.
  Control: u = clip(Kp*S_s + Kd*dS_s/dt, 0, umax)   (S_s: low-passed S_hat, derivative = 100 ms difference)
  Actuators:  pyr_ad  : delayed-feedback gain K = u           (adaptive Pyragas, needs period T0)
              gain_ad : output-feedback gain gamma = 1 + u    (no period knowledge needed)
  'oracle' variants use the true windowed scatter instead of B's estimate (separates B quality from control law).
"""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from force_scatter import (N, P_CONN, G, TAU, DT, F0, RLS_EVERY, T_TRAIN_MS,
                           T_SETTLE_MS, T_TEST_MS, DF, ALPHA_RLS)

NB, RHO_B, TAU_B, WIN = 150, 1.1, 15.0, 2000      # observer size / spectral radius / tau(ms) / window(ms=steps)
STRIDE = 10                                         # label stride (steps)
LAB_LO, LAB_HI = -3.5, -1.66                        # log10 label range mapped to S in [0,1] (from open-loop diagnostics)
GIN = 3.0                                           # observer input gain
T0 = int(round(1000.0 / F0 / DT))
LP = 100                                            # steps: smoothing / derivative lag (100 ms)


def win_scatter(y):
    """Local scatter proxy S in [0,1]: mean-square instantaneous-frequency deviation from F0 (phase noise) over the window.
    Spectral line broadening is a long-window property; a 1 s spectrum cannot see it (checked), this proxy can."""
    n = len(y)
    Y = np.fft.fft(y - y.mean())
    h = np.zeros(n); h[0] = 1; h[1:n // 2] = 2; h[n // 2] = 1
    ph = np.unwrap(np.angle(np.fft.ifft(Y * h)))
    f = np.diff(ph) / (2 * np.pi * DT / 1000.0)
    f = np.convolve(f, np.ones(50) / 50, mode="same")[250:-250]
    lab = np.log10(np.mean(((f - F0) / F0) ** 2) + 1e-5)
    return float(np.clip((lab - LAB_LO) / (LAB_HI - LAB_LO), 0.0, 1.0))


class A:
    def __init__(self, rng):
        self.rng = rng
        self.J = G * rng.standard_normal((N, N)) * (rng.random((N, N)) < P_CONN) / np.sqrt(P_CONN * N)
        self.wf = rng.uniform(-1, 1, N)
        self.w = np.zeros(N)
        self.zbuf = np.zeros(T0 + 1)
        self.reset()

    def reset(self):
        self.x = 0.5 * self.rng.standard_normal(N)
        self.z = 0.0
        self.zbuf[:] = 0.0

    def step(self, t, sigma=0.0, gamma=1.0, K=0.0):
        r = np.tanh(self.x)
        zd = self.zbuf[t % (T0 + 1)]
        fb = gamma * self.z + K * (zd - self.z)
        xn = self.x + DT / TAU * (-self.x + self.J @ r + self.wf * fb)
        if sigma:
            xn = xn + sigma * np.sqrt(DT / TAU) * self.rng.standard_normal(N)
        self.x = xn
        r = np.tanh(xn)
        self.z = float(self.w @ r)
        self.zbuf[t % (T0 + 1)] = self.z
        return r

    def train(self, sigma=0.0, K=0.0):
        P = np.eye(N) / ALPHA_RLS
        for t in range(int(T_TRAIN_MS / DT)):
            r = self.step(t, sigma=sigma, K=K)
            if t % RLS_EVERY == 0:
                f = np.sin(2 * np.pi * F0 * t * DT / 1000.0)
                Pr = P @ r
                P -= np.outer(Pr, Pr) / (1.0 + r @ Pr)
                self.w -= (self.z - f) * (P @ r)
                self.z = float(self.w @ r)
                self.zbuf[t % (T0 + 1)] = self.z


class B:
    def __init__(self, rng):
        self.W = RHO_B * rng.standard_normal((NB, NB)) * (rng.random((NB, NB)) < 0.1) / np.sqrt(0.1 * NB)
        self.win = GIN * rng.uniform(-1, 1, NB)
        self.x = np.zeros(NB)
        self.wout = np.zeros(2 * NB)
        self.mu = np.zeros(2 * NB)
        self.b = 0.0

    def step(self, z):
        self.x = self.x + DT / TAU_B * (-self.x + np.tanh(self.W @ self.x + self.win * z) - 0.0)
        return self.x

    def feats(self, x=None):
        x = self.x if x is None else x
        return np.concatenate([x, x * x])

    def fit(self, X, y, beta=1e-3):
        mu = X.mean(0)
        Xc = X - mu
        self.wout = np.linalg.solve(Xc.T @ Xc + beta * len(X) * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
        self.mu = mu
        self.b = y.mean()

    def read(self):
        return float((self.feats() - self.mu) @ self.wout + self.b)


def collect_and_fit(a, b, rng):
    """open loop: A under random noise segments; fit B -> windowed scatter."""
    levels = [0.0, 0.1, 0.2, 0.3, 0.4]
    n_seg, seg = 24, 3000
    zs, Xs = [], []
    a.reset()
    t = 0
    for _ in range(n_seg):
        sg = levels[rng.integers(len(levels))]
        for _ in range(seg):
            a.step(t, sigma=sg)
            b.step(a.z)
            zs.append(a.z)
            if t % STRIDE == 0:
                Xs.append(b.feats())
            t += 1
    zs = np.array(zs)
    idx = np.arange(0, len(zs), STRIDE)
    keep = idx >= WIN
    X = np.array(Xs)[keep]
    y = np.array([win_scatter(zs[i - WIN + 1:i + 1]) for i in idx[keep]])
    n = len(y)
    ntr = int(n * 0.75)
    b.fit(X[:ntr], y[:ntr])
    pred = (X[ntr:] - b.mu) @ b.wout + b.b
    r2 = 1 - ((pred - y[ntr:]) ** 2).sum() / (((y[ntr:] - y[ntr:].mean()) ** 2).sum() + 1e-30)
    b.fit(X, y)
    return float(r2), float(y.mean())


def closed_loop(a, b, cond, sigma, rng):
    act, Kp, Kd, oracle = cond["act"], cond.get("Kp", 0), cond.get("Kd", 0), cond.get("oracle", False)
    n = int((T_SETTLE_MS + T_TEST_MS) / DT)
    a.reset()
    b.x = np.zeros(NB)
    out = np.zeros(n)
    S_hist = np.zeros(n)
    Ss_arr = np.zeros(n)
    u_hist = np.zeros(n)
    S_s = 0.0
    u = 0.0
    umax = 1.0 if act == "pyr_ad" else 2.0
    for t in range(n):
        if act == "pyr_fixed":
            K, gam = cond["K"], 1.0
        elif act == "pyr_ad":
            K, gam = u, 1.0
        elif act == "gain_ad":
            K, gam = 0.0, 1.0 + u
        else:
            K, gam = 0.0, 1.0
        a.step(t, sigma=sigma, gamma=gam, K=K)
        b.step(a.z)
        out[t] = a.z
        if act in ("pyr_ad", "gain_ad"):
            if t >= WIN:
                if oracle:
                    S = win_scatter(out[t - WIN + 1:t + 1]) if t % STRIDE == 0 else S_hist[t - 1]
                else:
                    S = min(max(b.read(), 0.0), 1.0)
                S_hist[t] = S
                S_s += (S - S_s) * (DT / LP)
            Ss_arr[t] = S_s
            D = (S_s - Ss_arr[t - LP]) / (LP * DT / 1000.0) if t >= LP else 0.0
            u = min(max(Kp * S_s + Kd * D, 0.0), umax) if t >= WIN else 0.0
            u_hist[t] = u
        if not np.isfinite(a.z) or abs(a.z) > 10:
            return dict(blown=True)
    y_all = out[int(T_SETTLE_MS / DT):]
    y_late = out[-10000:]
    def sc(y):
        y = y - y.mean()
        s = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        s[0] = 0
        f = np.fft.rfftfreq(len(y), DT / 1000.0)
        return float(1 - s[np.abs(f - F0) <= DF].sum() / (s.sum() + 1e-30))
    return dict(blown=False, scatter=sc(y_all), scatter_late=sc(y_late),
                rms=float(np.sqrt(np.mean((y_all - y_all.mean()) ** 2))),
                u_mean=float(u_hist[-10000:].mean()))


CONDS = ([dict(name="base", act="none"),
          dict(name="pyr_fixed K=0.3", act="pyr_fixed", K=0.3),
          dict(name="pyr_fixed K=1.0", act="pyr_fixed", K=1.0)]
         + [dict(name=f"{act} Kp={kp} Kd={kd}", act=act, Kp=kp, Kd=kd)
            for act in ("pyr_ad", "gain_ad") for kp, kd in ((2, 0), (5, 0), (5, 1), (5, 3))]
         + [dict(name=f"{act} Kp=5 Kd=1 ORACLE", act=act, Kp=5, Kd=1, oracle=True)
            for act in ("pyr_ad", "gain_ad")])
SIGMAS = (0.1, 0.3)


def job(seed):
    rng = np.random.default_rng(1000 + seed)
    a, b = A(rng), B(rng)
    a.train()
    r2, ymean = collect_and_fit(a, b, rng)
    res = []
    for c in CONDS:
        for sg in SIGMAS:
            r = closed_loop(a, b, c, sg, np.random.default_rng(seed * 7 + 1))
            res.append(dict(cond=c["name"], sigma=sg, seed=seed, **r))
    return dict(seed=seed, b_r2=r2, label_mean=ymean, runs=res)


if __name__ == "__main__":
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if len(sys.argv) > 2 and sys.argv[2] == "quick":
        CONDS[:] = CONDS[:2] + CONDS[5:6]
    t0 = time.time()
    with Pool(4) as p:
        out = p.map(job, range(nseed), chunksize=1)
    json.dump(out, open("experiments/results_observer.json", "w"))
    print(f"{nseed} seeds in {time.time()-t0:.0f}s; observer held-out R2 per seed:",
          [round(o['b_r2'], 2) for o in out])
    print(f"{'cond':<28}{'sig':>5}{'ok':>5}{'med':>8}{'mean':>8}{'sd':>7}{'late med':>10}{'u':>6}")
    for c in CONDS:
        for sg in SIGMAS:
            rs = [r for o in out for r in o["runs"] if r["cond"] == c["name"] and r["sigma"] == sg]
            ok = [r for r in rs if not r["blown"]]
            if not ok:
                print(f"{c['name']:<28}{sg:>5}  all blown"); continue
            v = np.array([r["scatter"] for r in ok]); vl = np.array([r["scatter_late"] for r in ok])
            print(f"{c['name']:<28}{sg:>5}{len(ok):>3}/{len(rs)}{np.median(v):8.3f}{v.mean():8.3f}{v.std(ddof=1) if len(v)>1 else 0:7.3f}"
                  f"{np.median(vl):10.3f}{np.mean([r['u_mean'] for r in ok]):6.2f}")
