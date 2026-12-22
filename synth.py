import numpy as np
from config import SAMPLE_RATE


def make_note(freq, duration=1.0, volume=0.3):
    """Pure sine wave (version 1 of PyKey)."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = volume * np.sin(2 * np.pi * freq * t)
    return wave


def build_wave(freq, ratios, rel_amps, duration=2.0, volume=0.3,
               a=0.9, tau1=0.3, tau2=2.5, attack=0.005, release=0.05):

    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    wave = np.zeros(len(t))
    for r, A in zip(ratios, rel_amps):
        f = r * freq
        if f >= SAMPLE_RATE / 2:          
            continue
        wave += A * np.sin(2 * np.pi * f * t)

    
    env = a * np.exp(-t / tau1) + (1 - a) * np.exp(-t / tau2)
    env *= np.minimum(1, t / attack)              
    n_rel = int(release * SAMPLE_RATE)
    env[-n_rel:] *= np.linspace(1, 0, n_rel)     
    wave *= env

    
    wave *= volume / np.max(np.abs(wave))
    return wave


def build_sustained(freq, ratios, rel_amps, duration=8.0, volume=0.3, attack=0.2):
   
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    wave = np.zeros(len(t))
    for r, A in zip(ratios, rel_amps):
        f = r * freq
        if f >= SAMPLE_RATE / 2:
            continue
        wave += A * np.sin(2 * np.pi * f * t)

    env = np.ones(len(t))
    n_att = int(attack * SAMPLE_RATE)
    env[:n_att] = 0.5 * (1 - np.cos(np.pi * np.arange(n_att) / n_att))
    wave *= env

    wave *= volume / np.max(np.abs(wave))
    return wave