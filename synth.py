import numpy as np
from config import SAMPLE_RATE

def make_note(freq, duration=1.0, volume = 0.3):
    t = np.linspace(0, duration, int(SAMPLE_RATE*duration), endpoint=False)
    wave = volume*np.sin(2*np.pi*freq*t)
    return wave


"""
synth.py - Sound synthesis for PyKey.

DIGITAL SOUND
-------------
Sound is a pressure wave p(t). A computer stores it by SAMPLING: the wave
is measured at evenly spaced instants separated by dt = 1 / SAMPLE_RATE
(~22.7 microseconds at 44.1 kHz). A note of duration T seconds is
therefore an array of N = SAMPLE_RATE * T numbers.

PURE TONE
---------
The simplest periodic sound is a sinusoid:

        y(t) = A * sin(2*pi*f*t)

    A        amplitude - sets loudness (here: the `volume` argument)
    f        frequency in Hz - sets the perceived pitch
    2*pi*f   angular frequency omega (rad/s); one full cycle every 1/f seconds
    (phase)  assumed 0 here; a constant phase shift does not change how a
             single tone sounds

A pure sine wave has energy at exactly ONE frequency, so its spectrum
is a single peak at f. Real instruments sound different because they
produce a fundamental f PLUS overtones (harmonics at 2f, 3f, 4f, ...)
with instrument-specific amplitudes. Later versions extend this to
additive synthesis:

        y(t) = sum over n of  A_n * sin(2*pi*n*f*t)

where the A_n are measured from Fourier analysis of the Iowa samples.

"""

def build_wave(freq, ratios, rel_amps, duration=2.0, volume=0.3,
               a=0.9, tau1=0.3, tau2=2.5, attack=0.005, release=0.05):
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    # sum of harmonics
    wave = np.zeros(len(t))
    for r, A in zip(ratios, rel_amps):
        f = r * freq
        if f >= SAMPLE_RATE / 2:
            continue
        wave += A * np.sin(2 * np.pi * f * t)

    # amplitude envelope: two-stage decay, short attack ramp, release fade
    env = a * np.exp(-t / tau1) + (1 - a) * np.exp(-t / tau2)
    env *= np.minimum(1, t / attack)              # 0 -> 1 over `attack` seconds
    n_rel = int(release * SAMPLE_RATE)
    env[-n_rel:] *= np.linspace(1, 0, n_rel) 
    wave *= env

    # normalize so the loudest point equals `volume`
    wave *= volume / np.max(np.abs(wave))
    return wave