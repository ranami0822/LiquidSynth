"""E7: pitch-variable FORCE sine generator. A scalar pitch input c (octaves*2) drives the reservoir through input weights;
one readout is trained on a random sequence of 5 pitches (phase-continuous sine target). Tested on untrained pitches
(interpolation) and beyond the range (extrapolation).  Base F0 = 5 Hz in sim units (x44.1 -> 220.5 Hz as audio).
Conditions: P0 plain / P1 noise-trained (sigma 0.3) / P2 noise-trained + delayed feedback K=0.3 with delay = current period."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from force_scatter import P_CONN, G, TAU, DT, RLS_EVERY, ALPHA_RLS

N = int(os.environ.get('E7_N', 300)); GIN = float(os.environ.get('E7_GIN', 1.0)); POP = int(os.environ.get('E7_POP', 0))

F_BASE = 5.0
TRAIN_ST = [-6, -3, 0, 3, 6]
TEST_ST = [-9, -6, -4.5, -3, -1.5, 0, 1.5, 3, 4.5, 6, 9]
SIGMAS = (0.0, 0.3)
T_TRAIN_S, T_SETTLE_S, T_MEAS_S = int(os.environ.get('E7_TRAIN', 60)), 3, 12
L = 600
CONDS = {"P0 plain": (0.0, 0.0), "P1 noise-train": (0.3, 0.0), "P2 noise+delay": (0.3, 0.3)}

def freq(st): return F_BASE * 2 ** (st / 12.0)
def cin(st):                                      # +-1 at +-6 semitones; optional RBF population code
    c = st / 6.0
    if not POP: return np.array([c])
    mu = np.linspace(-1, 1, POP); return np.exp(-(c - mu) ** 2 / (2 * 0.35 ** 2))
def tdel(st): return int(round(1000.0 / freq(st) / DT))

class PN:
    def __init__(self, rng, gin=None):
        gin = GIN if gin is None else gin
        self.rng = rng
        self.J = G * rng.standard_normal((N, N)) * (rng.random((N, N)) < P_CONN) / np.sqrt(P_CONN * N)
        self.wf = rng.uniform(-1, 1, N); self.win = gin * rng.uniform(-1, 1, (N, max(POP, 1)))
        self.w = np.zeros(N); self.hist = np.zeros(L); self.reset()
    def reset(self):
        self.x = 0.5 * self.rng.standard_normal(N); self.z = 0.0; self.hist[:] = 0.0
    def step(self, t, st, sigma=0.0, K=0.0):
        r = np.tanh(self.x)
        fb = self.z + (K * (self.hist[(t - 1 - tdel(st)) % L] - self.z) if K else 0.0)
        xn = self.x + DT / TAU * (-self.x + self.J @ r + self.wf * fb + self.win @ cin(st))
        if sigma: xn = xn + sigma * np.sqrt(DT / TAU) * self.rng.standard_normal(N)
        self.x = xn; r = np.tanh(xn); self.z = float(self.w @ r); self.hist[t % L] = self.z
        return r
    def train(self, sigma, K):
        P = np.eye(N) / ALPHA_RLS; rng = self.rng; t = 0; phase = 0.0
        n = int(T_TRAIN_S * 1000 / DT)
        while t < n:
            st = TRAIN_ST[rng.integers(len(TRAIN_ST))]; hold = int(rng.uniform(1.5, 3.0) * 1000 / DT)
            for _ in range(hold):
                if t >= n: break
                r = self.step(t, st, sigma, K); phase += 2 * np.pi * freq(st) * DT / 1000.0
                if t % RLS_EVERY == 0:
                    Pr = P @ r; P -= np.outer(Pr, Pr) / (1.0 + r @ Pr)
                    self.w -= (self.z - np.sin(phase)) * (P @ r); self.z = float(self.w @ r); self.hist[t % L] = self.z
                t += 1

def measure(y, f_t):
    y = y - y.mean(); fs = 1000.0 / DT; nfft = 8 * len(y)
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), nfft)) ** 2; f = np.fft.rfftfreq(nfft, 1 / fs)
    band = (f > 0.5 * f_t) & (f < 2 * f_t); f_est = f[band][np.argmax(s[band])]
    cents = 1200 * np.log2(f_est / f_t)
    s0 = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2; s0[0] = 0; f0 = np.fft.rfftfreq(len(y), 1 / fs)
    return dict(cents=float(cents), scatter=float(1 - s0[np.abs(f0 - f_t) <= 0.3].sum() / (s0.sum() + 1e-30)),
                rms=float(np.sqrt(np.mean(y ** 2))))

def job(args):
    seed, name = args; s_tr, K = CONDS[name]
    rng = np.random.default_rng(2000 + seed); a = PN(rng); a.train(s_tr, K); out = []
    for st in TEST_ST:
        for sg in SIGMAS:
            a.reset(); a.rng = np.random.default_rng(seed * 13 + 5); n = int((T_SETTLE_S + T_MEAS_S) * 1000 / DT); z = np.zeros(n)
            for t in range(n):
                a.step(t, st, sg, K); z[t] = a.z
                if not np.isfinite(a.z) or abs(a.z) > 10: break
            if not np.isfinite(a.z) or abs(a.z) > 10: out.append(dict(seed=seed, cond=name, st=st, sigma=sg, blown=True)); continue
            out.append(dict(seed=seed, cond=name, st=st, sigma=sg, blown=False, **measure(z[int(T_SETTLE_S * 1000 / DT):], freq(st))))
    return out

if __name__ == "__main__":
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CONDS)
    names = [k for k in CONDS if any(k.startswith(x) for x in names)] if len(sys.argv) > 2 else list(CONDS)
    t0 = time.time()
    with Pool(4) as p: res = [r for o in p.map(job, [(s, n) for s in range(nseed) for n in names], chunksize=1) for r in o]
    json.dump(res, open(os.environ.get('E7_OUT', 'results_e7.json'), 'w')); print(f"{time.time()-t0:.0f}s")
    print(f"{'cond':<16}{'sig':>4}{'semitone':>9}{'|cents| med':>12}{'scatter med':>12}{'max':>7}{'rms med':>8}{'bad':>5}")
    for name in names:
        for sg in SIGMAS:
            for st in TEST_ST:
                rs = [r for r in res if r["cond"] == name and r["sigma"] == sg and r["st"] == st]
                ok = [r for r in rs if not r["blown"]]
                if not ok: print(name, sg, st, "all blown"); continue
                c = np.array([abs(r["cents"]) for r in ok]); sc = np.array([r["scatter"] for r in ok]); rm = np.array([r["rms"] for r in ok])
                bad = sum((x["scatter"] > 0.3) or x["rms"] < 0.4 or not np.isfinite(x["cents"]) or abs(x["cents"]) > 50 for x in ok)
                print(f"{name:<16}{sg:>4}{st:>9}{np.nanmedian(c):12.1f}{np.median(sc):12.3f}{sc.max():7.2f}{np.median(rm):8.2f}{bad:>4}/{len(ok)}")
