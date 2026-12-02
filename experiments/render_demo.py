"""Render demo audio from the FORCE sine generator. 1 simulation step = 1 audio sample @44.1 kHz, so the 200-step
period is 220.5 Hz. (The 5 Hz / dt=1 ms experiments are the same system with a different time label.)
  demo1_chaos_to_sine.wav : feedback OFF (free chaos) -> feedback ON (pulled into a sine) -> noise ramp up/down
  demo2_plain_vs_robust.wav : same noise (sigma 0.3) on a plain net, then on noise-trained + delay-feedback net
"""
import sys, wave
import numpy as np
from force_observer import A

SR = 44100
F_AUDIO = SR / 200.0
SEED = 3

def write_wav(path, x):
    x = x / (np.abs(x).max() + 1e-9) * 0.7
    fade = int(0.02 * SR); x[:fade] *= np.linspace(0, 1, fade); x[-fade:] *= np.linspace(1, 0, fade)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())

def render(a, plan):
    """plan: list of (seconds, gamma, K, sigma_start, sigma_end)"""
    out, t = [], 0
    for sec, gam, K, s0, s1 in plan:
        n = int(sec * SR)
        sig = np.linspace(s0, s1, n)
        seg = np.zeros(n)
        for i in range(n):
            a.step(t, sigma=float(sig[i]), gamma=gam, K=K); seg[i] = a.z; t += 1
        out.append(seg)
    return out

def demo1(_):
    rng = np.random.default_rng(1000 + SEED)
    a = A(rng); a.train(sigma=0.3, K=0.3); a.reset()
    K = 0.3
    segs = render(a, [(2.5, 0.0, 0.0, 0, 0),          # free chaos
                      (2.5, 1.0, K, 0, 0),            # feedback on -> sine
                      (2.0, 1.0, K, 0, 0.5),          # noise ramps up
                      (2.0, 1.0, K, 0.5, 0.0),        # and back down
                      (1.0, 1.0, K, 0, 0)])
    x = np.concatenate(segs); write_wav("../demo/demo1_chaos_to_sine.wav", x.copy())
    return [s.copy() for s in segs]

def demo2(_):
    rng = np.random.default_rng(1000 + SEED)
    a = A(rng); a.train(); a.reset()
    plain = render(a, [(1.0, 1.0, 0.0, 0, 0), (5.0, 1.0, 0.0, 0.3, 0.3)])
    rng = np.random.default_rng(1000 + SEED)
    b = A(rng); b.train(sigma=0.3, K=0.3); b.reset()
    robust = render(b, [(1.0, 1.0, 0.3, 0, 0), (5.0, 1.0, 0.3, 0.3, 0.3)])
    gap = np.zeros(int(0.5 * SR))
    x = np.concatenate([plain[0], plain[1], gap, robust[0], robust[1]])
    write_wav("../demo/demo2_plain_vs_robust.wav", x.copy())
    return [p.copy() for p in plain] + [r.copy() for r in robust]

def tone_stats(y):
    y = y - y.mean(); s = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2; s[0] = 0
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return f[s.argmax()], s[np.abs(f - F_AUDIO) <= 5].sum() / (s.sum() + 1e-30)

if __name__ == "__main__":
    import os; os.makedirs("../demo", exist_ok=True)
    r1 = demo1(0)
    r2 = demo2(0)
    names1 = ["free chaos (fb off)", "fb on: settling->sine", "noise ramp up", "noise ramp down", "tail"]
    print(f"F0 = {F_AUDIO:.1f} Hz.  tone = power within +-5 Hz of F0 / total")
    for n, s in zip(names1, r1):
        pk, fr = tone_stats(s[-int(1.0 * SR):] if len(s) > SR else s); print(f"demo1 {n:<24} peak {pk:7.1f} Hz  tone {fr:.3f}  rms {s.std():.2f}")
    for n, s in zip(["plain settle", "plain sigma .3", "robust settle", "robust sigma .3"], r2):
        pk, fr = tone_stats(s[-int(1.0 * SR):] if len(s) > SR else s); print(f"demo2 {n:<24} peak {pk:7.1f} Hz  tone {fr:.3f}  rms {s.std():.2f}")
