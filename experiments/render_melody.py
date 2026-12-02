"""Pitch by clocking: the reservoir (trained once at 200 steps/period, noise-trained + delay K=0.3) is advanced at
200*f steps per second; output is linearly interpolated onto the 44.1 kHz audio grid. No retraining, no pitch input.
Writes demo/demo3_melody_clocked_pitch.wav and prints per-note pitch error (cents), tone purity, first-cycle accuracy."""
import wave, sys
import numpy as np
from force_observer import A

SR, SPP = 44100, 200
SEED = 3
K, SIG_TRAIN = 0.3, 0.3

def build_plan():
    arp = [("C4", 261.63), ("E4", 329.63), ("G4", 392.00), ("C5", 523.25), ("G4", 392.00), ("E4", 329.63), ("C4", 261.63), ("G3", 196.00)]
    plan = [(n, f, 0.5, 0.0) for n, f in arp]                       # clean arpeggio
    plan += [("glide 220->440", None, 1.5, 0.0), ("A4", 440.0, 0.5, 0.0), ("A2", 110.0, 0.8, 0.0)]
    plan += [(n + " (noise .3)", f, 0.5, 0.3) for n, f in arp]      # same arpeggio under process noise
    return plan

def main():
    rng = np.random.default_rng(1000 + SEED)
    a = A(rng); a.train(sigma=SIG_TRAIN, K=K); a.reset()
    t = 0; acc = 0.0; z_prev = 0.0; out = []; seg_slices = []
    for name, f, dur, sig in build_plan():
        n = int(dur * SR); seg = np.zeros(n); fr = np.zeros(n)
        for i in range(n):
            ff = f if f else 220.0 * 2 ** (i / n)                    # exponential glide 220 -> 440
            fr[i] = ff; acc += SPP * ff / SR
            while acc >= 1.0:
                z_prev = a.z; a.step(t, sigma=sig, K=K); t += 1; acc -= 1.0
            seg[i] = z_prev + (a.z - z_prev) * acc                   # linear interpolation within the step
        out.append(seg); seg_slices.append((name, f, sig, seg, fr))
    x = np.concatenate(out)
    env = np.ones_like(x); pos = 0; ramp = int(0.01 * SR)
    for seg in out:
        env[pos:pos + ramp] *= np.linspace(0, 1, ramp); env[pos + len(seg) - ramp:pos + len(seg)] *= np.linspace(1, 0, ramp); pos += len(seg)
    y = x * env; y = y / np.abs(y).max() * 0.7
    import os; os.makedirs("../demo", exist_ok=True)
    with wave.open("../demo/demo3_melody_clocked_pitch.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y * 32767).astype("<i2").tobytes())
    print(f"{'note':<20}{'target Hz':>10}{'zc Hz':>9}{'cents':>8}{'tone(+-5%)':>11}{'1st-cycle period err':>22}{'rms':>6}")
    for name, f, sig, seg, fr in seg_slices:
        body = seg[int(0.12 * SR):-int(0.02 * SR)]
        if f:
            y0 = body - body.mean(); zc = np.where((y0[:-1] < 0) & (y0[1:] >= 0))[0]
            fe = (len(zc) - 1) / ((zc[-1] - zc[0]) / SR) if len(zc) > 3 else float("nan")
            s = np.abs(np.fft.rfft(y0 * np.hanning(len(y0)))) ** 2; s[0] = 0; fq = np.fft.rfftfreq(len(y0), 1 / SR)
            tone = s[np.abs(fq - f) <= 0.05 * f].sum() / (s.sum() + 1e-30)
            z0 = seg - seg.mean(); zc0 = np.where((z0[:-1] < 0) & (z0[1:] >= 0))[0]
            fc = (SR / f - np.diff(zc0)[0]) / (SR / f) * 100 if len(zc0) > 2 else float("nan")   # first full cycle after note start
            print(f"{name:<20}{f:>10.1f}{fe:>9.1f}{1200*np.log2(fe/f):>8.1f}{tone:>11.3f}{fc:>21.1f}%{body.std():>6.2f}")
        else:
            y0 = seg - seg.mean(); zc = np.where((y0[:-1] < 0) & (y0[1:] >= 0))[0]
            per = np.diff(zc) / SR; tm = zc[1:] / SR; ft = 220.0 * 2 ** (zc[1:] / len(seg))
            err = 1200 * np.log2((1 / per) / ft)
            print(f"{name:<20}{'220->440':>10}{'':>9}{np.median(np.abs(err)):>8.1f}{'':>11}{'(median |cents| over cycles, max %.0f)' % np.abs(err).max():>22}{body.std():>6.2f}")

if __name__ == "__main__":
    main()
