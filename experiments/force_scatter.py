"""Phase 0 experiments E1-E4: does a second chaos / delayed feedback / clock input
reduce spectral scatter of a FORCE-trained sine generator?

Setup follows Sussillo & Abbott 2009 (docs/knowledge/reservoir.md §4):
  tau dx/dt = -x + J r + wf z (+ extras),  r = tanh(x),  z = w.r,  RLS on w.
Time unit is ms (tau=10, dt=1). Target is a sine of F0 Hz (a time-scaled stand-in for an audio
tone: spectral metrics are scale-free in f/F0).

Conditions
  E1 base      : single chaotic net + output feedback
  E2 chaosB    : + drive from an independent free-running chaotic net B (strength k)
  E3 pyragas   : + delayed feedback K*(z(t-T0)-z(t)) through the feedback weights
  E4 clock     : + pulse-train input at F0 (period-locked)
Scatter = 1 - (power within +-DF Hz of F0) / (total power excluding DC)   [lower = purer tone]
"""
import argparse, json, sys, time
import numpy as np
from multiprocessing import Pool

N, P_CONN, G = 300, 0.1, 1.5
TAU, DT = 10.0, 1.0            # ms
F0 = 5.0                       # Hz (period 200 ms = 20 tau)
RLS_EVERY = 2                  # steps
T_TRAIN_MS, T_SETTLE_MS, T_TEST_MS = 20000, 2000, 20480
DF = 0.3                       # Hz half-width of the "tone" band
ALPHA_RLS = 1.0


def make_cfg(name, level):
    c = dict(name=name, k=0.0, K=0.0, clock=0.0)
    if name == "chaosB":
        c["k"] = level
    elif name == "pyragas":
        c["K"] = level
    elif name == "clock":
        c["clock"] = level
    c["level"] = level
    return c


def run(args):
    cfg, seed, sigma = args
    rng = np.random.default_rng(seed)
    J = G * rng.standard_normal((N, N)) * (rng.random((N, N)) < P_CONN) / np.sqrt(P_CONN * N)
    wf = rng.uniform(-1, 1, N)
    win = rng.uniform(-1, 1, N)
    NB = N
    JB = G * rng.standard_normal((NB, NB)) * (rng.random((NB, NB)) < P_CONN) / np.sqrt(P_CONN * NB)
    Wc = rng.standard_normal((N, NB)) / np.sqrt(NB)
    x = 0.5 * rng.standard_normal(N)
    xb = 0.5 * rng.standard_normal(NB)
    w = np.zeros(N)
    Pm = np.eye(N) / ALPHA_RLS
    T0 = int(round(1000.0 / F0 / DT))          # period in steps
    zbuf = np.zeros(T0 + 1)
    pulse_w = int(10 / DT)
    k, K, clk = cfg["k"], cfg["K"], cfg["clock"]
    n_tr = int(T_TRAIN_MS / DT)
    n_te = int((T_SETTLE_MS + T_TEST_MS) / DT)
    z = 0.0
    out = np.zeros(n_te)
    blown = False
    noise_amp = sigma * np.sqrt(DT / TAU)

    def step(t_idx, training, noise):
        nonlocal x, xb, z
        r = np.tanh(x)
        rb = np.tanh(xb)
        zd = zbuf[t_idx % (T0 + 1)]            # z from T0 steps ago (buffer length T0+1 -> index overwritten later)
        fb = z + (K * (zd - z) if K else 0.0)
        drive = J @ r + wf * fb
        if k:
            drive = drive + k * (Wc @ rb)
        if clk:
            drive = drive + clk * win * (1.0 if (t_idx % T0) < pulse_w else 0.0)
        xn = x + DT / TAU * (-x + drive)
        if noise:
            xn = xn + noise_amp * rng.standard_normal(N)
        x = xn
        if k:
            xb = xb + DT / TAU * (-xb + JB @ rb)
        r = np.tanh(x)
        z = float(w @ r)
        zbuf[t_idx % (T0 + 1)] = z
        return r

    # --- training (noise-free, FORCE with feedback intact)
    for t in range(n_tr):
        r = step(t, True, False)
        if t % RLS_EVERY == 0:
            f = np.sin(2 * np.pi * F0 * t * DT / 1000.0)
            Pr = Pm @ r
            Pm -= np.outer(Pr, Pr) / (1.0 + r @ Pr)
            e = z - f
            w -= e * (Pm @ r)
            z = float(w @ r)
            zbuf[t % (T0 + 1)] = z
    # --- test: frozen w, fresh random initial state (+ optional process noise)
    x = 0.5 * rng.standard_normal(N)
    xb = 0.5 * rng.standard_normal(NB)
    for t in range(n_te):
        step(n_tr + t, False, sigma > 0)
        out[t] = z
        if not np.isfinite(z) or abs(z) > 10:
            blown = True
            break
    if blown:
        return dict(cfg=cfg, seed=seed, sigma=sigma, blown=True)
    y = out[int(T_SETTLE_MS / DT):]
    y = y - y.mean()
    nfft = len(y)
    spec = np.abs(np.fft.rfft(y * np.hanning(nfft))) ** 2
    freqs = np.fft.rfftfreq(nfft, DT / 1000.0)
    spec[0] = 0.0
    tot = spec.sum() + 1e-30
    tone = spec[np.abs(freqs - F0) <= DF].sum()
    harm = sum(spec[np.abs(freqs - m * F0) <= DF].sum() for m in range(1, 7))
    rms = float(np.sqrt(np.mean(y ** 2)))
    # periodicity: zero-crossing period jitter (secondary)
    zc = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    per = np.diff(zc) * DT
    jit = float(per.std() / per.mean()) if len(per) > 3 else float("nan")
    return dict(cfg=cfg, seed=seed, sigma=sigma, blown=False,
                scatter=float(1 - tone / tot), nonharm=float(1 - harm / tot),
                rms=rms, jitter=jit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.0, 0.1])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="experiments/results.json")
    a = ap.parse_args()
    conds = [make_cfg("base", 0)]
    conds += [make_cfg("chaosB", v) for v in (0.1, 0.3, 1.0)]
    conds += [make_cfg("pyragas", v) for v in (0.1, 0.3, 1.0)]
    conds += [make_cfg("clock", v) for v in (0.5, 1.0, 2.0)]
    if a.quick:
        conds = conds[:2]
    jobs = [(c, s, sg) for c in conds for sg in a.sigma for s in range(a.seeds)]
    t0 = time.time()
    with Pool(4) as p:
        res = p.map(run, jobs, chunksize=1)
    json.dump(res, open(a.out, "w"))
    print(f"{len(jobs)} runs in {time.time()-t0:.0f}s")
    print(f"{'cond':<14}{'sigma':>6}{'ok/n':>7}{'scatter':>10}{'nonharm':>10}{'rms':>7}{'jitter':>8}")
    for c in conds:
        for sg in a.sigma:
            rs = [r for r in res if r["cfg"] == c and r["sigma"] == sg]
            ok = [r for r in rs if not r["blown"]]
            def m(key):
                v = [r[key] for r in ok if np.isfinite(r[key])]
                return f"{np.mean(v):.3f}" if v else "  -"
            print(f"{c['name']+':'+str(c['level']):<14}{sg:>6}{len(ok):>4}/{len(rs):<3}"
                  f"{m('scatter'):>10}{m('nonharm'):>10}{m('rms'):>7}{m('jitter'):>8}")


if __name__ == "__main__":
    main()
