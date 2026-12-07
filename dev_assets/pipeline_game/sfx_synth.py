#!/usr/bin/env python3
"""
KeY - procedural SFX synthesiser (v0.00.0.6)
Renders every sound effect of the engine into assets/game/sfx/*.wav (44.1 kHz, 16-bit, mono).
No music yet (separate milestone).   Usage: python3 dev_assets/pipeline_game/sfx_synth.py
"""
import os
import wave

import numpy as np
from scipy import signal

SR = 44100
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'assets', 'game', 'sfx'))
R = np.random.default_rng(1234)


def tt(d):
    return np.arange(int(SR * d)) / SR


def env(d, a=0.002, dec=8.0, curve=1.0):
    t = tt(d)
    e = np.exp(-t * dec) ** curve
    n = max(1, int(a * SR))
    e[:n] *= np.linspace(0, 1, n)
    return e


def noise(d):
    return R.uniform(-1, 1, int(SR * d))


def bp(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, min(hi, SR * 0.45)], 'bandpass', fs=SR, output='sos'), x)


def lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'lowpass', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'highpass', fs=SR, output='sos'), x)


def sweep(f0, f1, d, curve=2.0):
    t = tt(d)
    k = (t / d) ** (1.0 / curve) if curve != 1 else t / d
    f = f0 + (f1 - f0) * k
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def saw(f, d):
    t = tt(d)
    return 2 * ((t * f) % 1.0) - 1


def pad(x, d):
    out = np.zeros(int(SR * d))
    out[:min(len(out), len(x))] = x[:len(out)]
    return out


def mix(*parts, d=None):
    d = d or max(len(p) for p in parts) / SR
    out = np.zeros(int(SR * d))
    for p in parts:
        if isinstance(p, tuple):
            off, p = p
        else:
            off = 0
        o = int(off * SR)
        n = min(len(p), len(out) - o)
        if n > 0:
            out[o:o + n] += p[:n]
    return out


def reverb(x, tail=0.5, wet=0.25):
    n = int(SR * tail)
    ir = R.normal(0, 1, n) * np.exp(-np.arange(n) / SR * (6.0 / tail))
    ir = lp(ir, 5000)
    y = signal.fftconvolve(x, ir)[:len(x) + n]
    y = y / (np.abs(y).max() + 1e-9) * np.abs(x).max()
    out = np.zeros(len(x) + n)
    out[:len(x)] += x
    return out + y * wet


def whoosh(d, lo=300, hi=3500, peak=0.5, power=1.0):
    n = noise(d)
    t = tt(d) / d
    out = np.zeros(len(n))
    for c in (0.0, 0.5, 1.0):
        f = lo * (hi / lo) ** c
        band = bp(n, f * 0.6, f * 1.6)
        w = np.exp(-((t - (peak - 0.18 + 0.36 * c)) ** 2) / 0.04)
        out += band * w
    return out * np.sin(np.pi * np.clip(t, 0, 1)) ** power


def bell(f, d, dec=4.0, ratio=2.76, idx=1.6):
    t = tt(d)
    return np.sin(2 * np.pi * f * t + idx * np.exp(-t * 6) * np.sin(2 * np.pi * f * ratio * t)) * np.exp(-t * dec)


def clang(base, d, dec=7.0):
    t = tt(d)
    out = np.zeros(len(t))
    for r, a in ((1.0, 1.0), (1.52, 0.8), (2.31, 0.7), (3.17, 0.5), (4.1, 0.35)):
        out += a * np.sin(2 * np.pi * base * r * t + R.uniform(0, 6)) * np.exp(-t * dec * (0.6 + 0.4 * r))
    return out


def gong(d=2.2):
    t = tt(d)
    out = np.zeros(len(t))
    for f, a, dc in ((98, 1.0, 1.4), (147, 0.7, 1.8), (196.5, 0.6, 2.2), (233, 0.5, 2.6), (311, 0.35, 3.2), (415, 0.25, 4.0)):
        out += a * np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * (f * 1.003) * t)) * np.exp(-t * dc)
    out += 0.45 * lp(noise(d), 2500) * np.exp(-t * 6)
    return out


def thump(d, f0, f1, dec):
    return sweep(f0, f1, d, 3.0) * env(d, 0.001, dec)


def sat(x, g=2.0):
    return np.tanh(x * g) / np.tanh(g)


class Sig(np.ndarray):
    """ndarray that zero-pads the shorter operand, so layered sounds of different length just add."""
    @staticmethod
    def _al(a, b):
        a = np.asarray(a, np.float64)
        b = np.asarray(b, np.float64)
        if a.ndim == 0 or b.ndim == 0:
            return a, b
        n = max(len(a), len(b))
        return np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b)))

    def __add__(self, o):
        a, b = Sig._al(self, o)
        return (a + b).view(Sig)
    __radd__ = __add__

    def __sub__(self, o):
        a, b = Sig._al(self, o)
        return (a - b).view(Sig)

    def __mul__(self, o):
        a, b = Sig._al(self, o)
        return (a * b).view(Sig)
    __rmul__ = __mul__


def _wrap(fn):
    def g(*a, **k):
        return np.asarray(fn(*a, **k), np.float64).view(Sig)
    return g


for _n in ('env noise bp lp hp sweep saw pad mix reverb whoosh bell clang gong thump sat').split():
    globals()[_n] = _wrap(globals()[_n])


def save(name, x, peak=0.85, fade=0.012):
    x = np.asarray(x, np.float64)
    x = x - np.mean(x)
    x = x / (np.abs(x).max() + 1e-9) * peak
    n = int(fade * SR)
    x[-n:] *= np.linspace(1, 0, n)
    x[:8] *= np.linspace(0, 1, 8)
    pcm = (np.clip(x, -1, 1) * 32767).astype('<i2')
    os.makedirs(OUT, exist_ok=True)
    with wave.open(os.path.join(OUT, name + '.wav'), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def build():
    # ---- UI --------------------------------------------------------------------------------
    save('ui_move', bell(1650, 0.07, 40, 2.0, 0.4) + 0.4 * bp(noise(0.07), 3000, 7000) * env(0.07, 0.0005, 70), 0.6)
    save('ui_select', mix(bell(880, 0.5, 7), (0.07, bell(1320, 0.6, 6)), (0.14, bell(1760, 0.7, 6) * 0.7)), 0.75)
    save('ui_back', sweep(700, 380, 0.16, 1.5) * env(0.16, 0.002, 14) + 0.3 * bell(520, 0.2, 14), 0.65)
    save('ui_denied', (np.sign(np.sin(2 * np.pi * 150 * tt(0.14))) * 0.5 + 0.5 * lp(noise(0.14), 800)) * env(0.14, 0.001, 12), 0.5)
    save('ui_start', reverb(gong(1.8) * 0.8 + mix(bell(440, 1.0, 3), (0.0, bell(660, 1.0, 3) * 0.6), d=1.8) * 0.5, 0.8, 0.3), 0.85)
    save('ui_count', bell(1200, 0.09, 30, 2.0, 0.5), 0.6)
    save('ui_ready', mix(bell(660, 0.4, 7), (0.09, bell(990, 0.7, 5)), (0.2, bell(1320, 0.9, 5) * 0.8)), 0.8)
    # ---- combat: hits ---------------------------------------------------------------------
    d = 0.16
    save('hit_light', bp(noise(d), 1500, 7000) * env(d, 0.0005, 38) + 0.7 * thump(d, 260, 90, 24) + 0.35 * clang(1900, d, 30), 0.8)
    d = 0.24
    save('hit_medium', sat(bp(noise(d), 700, 5500) * env(d, 0.0005, 22) + 0.9 * thump(d, 200, 60, 16) + 0.3 * clang(1400, d, 20), 1.6), 0.85)
    d = 0.42
    heavy = lp(noise(d), 3800) * env(d, 0.0005, 11) + 1.0 * thump(d, 150, 38, 9) + 0.35 * clang(900, d, 12)
    save('hit_heavy', reverb(sat(heavy, 2.4), 0.35, 0.18), 0.95)
    d = 0.5
    save('block', mix(clang(1250, d, 9) * 0.8, bp(noise(0.06), 2500, 9000) * env(0.06, 0.0003, 60), 0.4 * thump(0.1, 220, 110, 30)), 0.8)
    save('guard_break', reverb(sat(clang(700, 0.7, 5) + thump(0.4, 180, 45, 9) + hp(noise(0.5), 1500) * env(0.5, 0.001, 9), 1.5), 0.5, 0.2), 0.9)
    # ---- combat: swings / moves --------------------------------------------------------------
    save('whoosh_light', whoosh(0.16, 700, 6000, 0.45), 0.6)
    save('whoosh_med', whoosh(0.24, 450, 5000, 0.5), 0.7)
    save('whoosh_heavy', whoosh(0.36, 250, 4000, 0.5, 1.4) + 0.3 * lp(noise(0.36), 500) * np.sin(np.pi * tt(0.36) / 0.36), 0.8)
    save('jump', whoosh(0.2, 300, 2200, 0.7, 0.8) * 0.8 + 0.3 * sweep(160, 380, 0.2) * env(0.2, 0.002, 10), 0.5)
    save('land', lp(noise(0.14), 900) * env(0.14, 0.001, 30) + 0.8 * thump(0.14, 110, 55, 26), 0.6)
    save('roll', whoosh(0.34, 200, 1800, 0.5) * 0.9 + lp(noise(0.34), 600) * 0.35 * np.sin(np.pi * tt(0.34) / 0.34), 0.6)
    save('dash', whoosh(0.2, 500, 3500, 0.35), 0.5)
    save('grab', lp(noise(0.12), 1800) * env(0.12, 0.002, 28) + 0.6 * thump(0.12, 160, 80, 28), 0.7)
    save('throw', mix(whoosh(0.3, 300, 3500, 0.5), (0.26, thump(0.3, 140, 40, 12) + lp(noise(0.3), 1500) * env(0.3, 0.001, 16))), 0.9)
    save('knockdown', reverb(lp(noise(0.4), 1200) * env(0.4, 0.001, 12) + 1.0 * thump(0.45, 120, 35, 8), 0.35, 0.25), 0.9)
    # ---- specials / super ----------------------------------------------------------------------
    d = 1.1
    fire = lp(noise(d), 2500) * (np.sin(np.pi * np.clip(tt(d) / d, 0, 1)) ** 0.7)
    crack = sum(bp(noise(0.03), 1500, 6000) * env(0.03, 0.0003, 80) * R.uniform(0.3, 1) for _ in range(1)) if False else 0
    crk = np.zeros(int(SR * d))
    for k in range(34):
        o = int(R.uniform(0, d - 0.05) * SR)
        c = bp(noise(0.03), 1200, 7000) * env(0.03, 0.0003, 90) * R.uniform(0.2, 0.8)
        crk[o:o + len(c)] += c[:len(crk) - o]
    save('sp_fire', sat(fire * 0.9 + 0.8 * thump(d, 100, 40, 3.5) + crk * 0.6, 1.6), 0.9)
    parts = [whoosh(0.28, 600, 7000, 0.5)]
    for k in range(3):
        parts.append((0.14 + 0.07 * k, bell(3300 + 400 * k, 0.12, 40, 2.9, 0.5) * 0.6 + bp(noise(0.05), 3000, 9000) * env(0.05, 0.0003, 70) * 0.5))
    save('sp_shuriken', mix(*parts, d=0.5), 0.8)
    d = 1.0
    t = tt(d)
    beam = sum(np.sin(2 * np.pi * f * t * (1 + 0.002 * i) + np.sin(2 * np.pi * 5 * t)) for i, f in enumerate((220, 330, 441, 660, 884))) * 0.2
    beam = beam * np.minimum(1, t / 0.12) * np.exp(-np.maximum(t - 0.35, 0) * 3.8) + 0.5 * bp(noise(d), 2000, 9000) * env(d, 0.01, 4)
    save('sp_beam', reverb(beam + 0.9 * thump(0.35, 180, 50, 8), 0.5, 0.25), 0.9)
    parts = []
    for k in range(3):
        parts.append((0.0 + 0.11 * k, sweep(900 + 150 * k, 2800 + 300 * k, 0.12, 1.5) * env(0.12, 0.002, 12) * 0.8 + whoosh(0.1, 1500, 8000, 0.5) * 0.4))
    parts.append((0.36, bell(1760, 0.6, 5, 2.0, 1.0) * 0.8))
    save('sp_tri', reverb(mix(*parts, d=0.9), 0.4, 0.2), 0.85)
    parts = []
    for k in range(7):
        o = 0.05 * k
        parts.append((o, bp(noise(0.09), 700 + 150 * k, 2400 + 400 * k) * env(0.09, 0.003, 26) + 0.4 * sweep(400 + 90 * k, 1500, 0.08) * env(0.08, 0.002, 30)))
    save('sp_splash', mix(*parts, d=0.55), 0.8)
    d = 1.4
    t = tt(d)
    rise = sweep(70, 2600, 0.7, 2.0) * np.minimum(1, t[:int(SR * 0.7)] / 0.2 + 0.2) * 0.9 + 0.5 * saw(110, 0.7) * np.linspace(0.1, 1, int(SR * 0.7))
    rise = rise * np.linspace(0.2, 1, len(rise)) ** 1.5
    boom = sat(thump(0.7, 120, 32, 4.0) * 1.2 + hp(noise(0.7), 1200) * env(0.7, 0.002, 6) * 0.8, 1.5) + 0.6 * clang(520, 0.7, 4)
    save('super_flash', reverb(mix(rise, (0.62, boom), d=d), 0.8, 0.28), 0.95)
    save('super_hit', reverb(sat(thump(0.8, 160, 30, 4) * 1.2 + lp(noise(0.8), 5000) * env(0.8, 0.001, 5) + clang(800, 0.8, 5) * 0.6, 2.2), 0.7, 0.3), 1.0)
    # ---- match flow ---------------------------------------------------------------------------
    save('round_start', reverb(gong(2.0), 0.9, 0.35), 0.9)
    save('fight', reverb(mix(bell(523, 0.8, 4) * 0.8, bell(784, 0.8, 4) * 0.6, 0.9 * thump(0.5, 160, 45, 7), hp(noise(0.4), 1500) * env(0.4, 0.001, 9) * 0.5, d=1.0), 0.5, 0.25), 0.95)
    save('ko', reverb(mix(sat(thump(0.8, 140, 30, 4) * 1.1 + lp(noise(0.8), 4000) * env(0.8, 0.001, 6), 2.0), (0.0, sweep(900, 55, 1.2, 1.5) * env(1.2, 0.01, 2.5) * 0.45), (0.02, clang(640, 1.0, 3.5) * 0.5), d=1.6), 1.1, 0.35), 1.0)
    save('timeup', mix(np.sign(np.sin(2 * np.pi * 220 * tt(0.3))) * env(0.3, 0.003, 4) * 0.5, (0.35, np.sign(np.sin(2 * np.pi * 165 * tt(0.5))) * env(0.5, 0.003, 3) * 0.5), d=1.0), 0.7)
    notes = [(0.0, 523), (0.14, 659), (0.28, 784), (0.42, 1047)]
    save('victory', reverb(mix(*[(o, bell(f, 1.3, 2.6, 2.0, 0.9) * 0.8) for o, f in notes], (0.42, bell(784, 1.3, 2.6) * 0.5), (0.42, bell(659, 1.3, 2.6) * 0.5), d=1.8), 0.9, 0.35), 0.9)
    save('perfect', mix(*[(o, bell(f, 1.0, 3.0, 2.0, 1.0) * 0.8) for o, f in [(0.0, 784), (0.09, 988), (0.18, 1175), (0.27, 1568)]], d=1.4), 0.85)
    save('meter_full', mix(sweep(500, 2000, 0.25, 1.4) * env(0.25, 0.01, 6) * 0.6, (0.2, bell(1500, 0.6, 5, 2.0, 0.8)), d=0.9), 0.7)
    print('sfx ok', len(os.listdir(OUT)), 'files')


if __name__ == '__main__':
    build()
