"""E5: noise immunization (noise during FORCE training) vs. delayed feedback, paired by seed.
Success criterion (agreed with user): median scatter < 0.05 at test sigma=0.3 and no amplitude collapse (rms<0.5)."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from force_observer import A
from force_scatter import DT, F0, DF, T_SETTLE_MS, T_TEST_MS

CONDS = [("base", 0.0, 0.0), ("noise-train 0.1", 0.1, 0.0), ("noise-train 0.3", 0.3, 0.0), ("noise-train 0.5", 0.5, 0.0),
         ("delay K=0.3", 0.0, 0.3), ("delay K=0.3 + noise 0.3", 0.3, 0.3), ("delay K=1.0 + noise 0.3", 0.3, 1.0)]
SIGMAS = (0.0, 0.1, 0.3, 0.5)

def scatter(y):
    y = y - y.mean()
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2; s[0] = 0
    f = np.fft.rfftfreq(len(y), DT / 1000.0)
    return float(1 - s[np.abs(f - F0) <= DF].sum() / (s.sum() + 1e-30))

def job(seed):
    out = []
    for name, s_tr, K in CONDS:
        rng = np.random.default_rng(1000 + seed)
        a = A(rng); a.train(sigma=s_tr, K=K)
        for sg in SIGMAS:
            a.reset(); a.rng = np.random.default_rng(seed * 11 + 3)
            n = int((T_SETTLE_MS + T_TEST_MS) / DT); z = np.zeros(n); blown = False
            for t in range(n):
                a.step(t, sigma=sg, K=K); z[t] = a.z
                if not np.isfinite(a.z) or abs(a.z) > 10: blown = True; break
            if blown: out.append(dict(cond=name, sigma=sg, seed=seed, blown=True)); continue
            y = z[int(T_SETTLE_MS / DT):]
            out.append(dict(cond=name, sigma=sg, seed=seed, blown=False, scatter=scatter(y),
                            rms=float(np.sqrt(np.mean((y - y.mean()) ** 2)))))
    return out

if __name__ == "__main__":
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    t0 = time.time()
    with Pool(4) as p: res = [r for o in p.map(job, range(nseed), chunksize=1) for r in o]
    json.dump(res, open("results_e5.json", "w"))
    print(f"{nseed} seeds, {time.time()-t0:.0f}s")
    print(f"{'train cond':<26}{'test sig':>8}{'blown':>6}{'med':>8}{'p90':>8}{'max':>8}{'rms<.5':>7}")
    for name, _, _ in CONDS:
        for sg in SIGMAS:
            rs = [r for r in res if r["cond"] == name and r["sigma"] == sg]
            ok = [r for r in rs if not r["blown"]]
            v = np.array([r["scatter"] for r in ok])
            print(f"{name:<26}{sg:>8}{len(rs)-len(ok):>6}{np.median(v):8.3f}{np.percentile(v,90):8.3f}{v.max():8.3f}{sum(r['rms']<0.5 for r in ok):>7}")
