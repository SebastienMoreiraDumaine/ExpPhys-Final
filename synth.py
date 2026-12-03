import numpy as np
from config import SAMPLE_RATE

def make_note(freq, duration=1.0, volume = 0.5):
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