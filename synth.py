import numpy as np
from config import SAMPLE_RATE


def make_note(freq, duration=1.0, volume=0.3):
    """Pure sine wave (version 1 of PyKey)."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = volume * np.sin(2 * np.pi * freq * t)
    return wave


def build_wave(freq, ratios, rel_amps, duration=2.0, volume=0.3,
               a=0.9, tau1=0.3, tau2=2.5, attack=0.005, release=0.05):
    """Additive synthesis for struck notes (piano).

    freq      fundamental frequency (Hz), e.g. from KEY_NOTES
    ratios    r_n = f_n / f_1   (measured, includes inharmonicity)
    rel_amps  a_n = A_n / A_1   (measured harmonic amplitudes)
    a, tau1, tau2   two-stage decay: env = a e^(-t/tau1) + (1-a) e^(-t/tau2)
    attack, release fade-in / fade-out times (s) to avoid clicks
    """
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    # sum of harmonics
    wave = np.zeros(len(t))
    for r, A in zip(ratios, rel_amps):
        f = r * freq
        if f >= SAMPLE_RATE / 2:          # above Nyquist: can't be represented
            continue
        wave += A * np.sin(2 * np.pi * f * t)

    # amplitude envelope: two-stage decay, short attack ramp, release fade
    env = a * np.exp(-t / tau1) + (1 - a) * np.exp(-t / tau2)
    env *= np.minimum(1, t / attack)              # 0 -> 1 over `attack` seconds
    n_rel = int(release * SAMPLE_RATE)
    env[-n_rel:] *= np.linspace(1, 0, n_rel)      # fade out the last `release` seconds
    wave *= env

    
    wave *= volume / np.max(np.abs(wave))
    return wave


def build_sustained(freq, ratios, rel_amps, duration=8.0, volume=0.3, attack=0.2):
    """Additive synthesis for bowed / blown notes (violin) that last as long
    as the key is held.

    The envelope only contains the attack (a smooth rise over `attack` seconds,
    measured violin attacks: 140-320 ms) followed by a flat sustain. The release
    is done by the keyboard when the key is let go (pygame fadeout), so the
    note can stop at any moment. `duration` is the longest a key can be held.
    """
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    # sum of harmonics (same as build_wave)
    wave = np.zeros(len(t))
    for r, A in zip(ratios, rel_amps):
        f = r * freq
        if f >= SAMPLE_RATE / 2:
            continue
        wave += A * np.sin(2 * np.pi * f * t)

    # attack: smooth S-shaped rise from 0 to 1 (half a cosine), then flat at 1
    env = np.ones(len(t))
    n_att = int(attack * SAMPLE_RATE)
    env[:n_att] = 0.5 * (1 - np.cos(np.pi * np.arange(n_att) / n_att))
    wave *= env

    # normalize so the loudest point equals `volume`
    wave *= volume / np.max(np.abs(wave))
    return wave