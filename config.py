import numpy as np
SAMPLE_RATE = 44100

KEY_NOTES = {
    "1": 261.63,  # C4 (middle C)
    "2": 293.66,  # D4
    "3": 329.63,  # E4
    "4": 349.23,  # F4
    "5": 392.00,  # G4
    "6": 440.00,  # A4 (tuning reference)
    "7": 493.88,  # B4
    "8": 523.25,  # C5
    "9": 587.33,  # D5
    "0": 659.25,  # E5
}

SHARP_NOTES = {
    "1": 277.18,  # C#4
    "2": 311.13,  # D#4
    "4": 369.99,  # F#4
    "5": 415.30,  # G#4
    "6": 466.16,  # A#4
    "8": 554.37,  # C#5
    "9": 622.25,  # D#5
}

"""
SAMPLE RATE
-----------
SAMPLE_RATE = 44100 Hz (samples per second), the CD-audio standard.
By the Nyquist theorem, a sampled signal can only represent frequencies
up to half the sample rate: 44100 / 2 = 22050 Hz. This is above the
upper limit of human hearing (~20 kHz), so every audible overtone can be
represented. It also matches the University of Iowa samples (16-bit,
44.1 kHz), so synthesized notes and recorded samples can be compared
directly.

SCALE / TUNING
--------------
Notes use 12-tone equal temperament (12-TET) with the standard
reference pitch A4 = 440 Hz. In 12-TET, the octave (a 2:1 frequency
ratio) is divided into 12 equal semitones, each with ratio 2^(1/12) ~ 1.0595.
The frequency of a note n semitones away from A4 is:

        f = 440 * 2^(n/12)      e.g. C5 (n = +3): 440 * 2^(3/12) = 523.25 Hz

Equal temperament is what modern pianos and most fixed-pitch instruments
use, so the synthesized notes match the pitches in the Iowa recordings.
(Trade-off: intervals other than the octave are slightly off from the
"pure" whole-number ratios of just intonation - e.g. a 12-TET major third
is 2^(4/12) = 1.2599 instead of 5/4 = 1.25 - which produces slow beating
in chords.)

KEY RANGE
---------
Keys 1-0 play the C major scale from C4 (middle C, 261.63 Hz) to E5
(659.25 Hz). C major uses only the natural notes (no sharps/flats),
which keeps the 10-key layout simple. The range C4-E5 lies within the
playable range of all six instruments in the project (violin, guitar,
piano, flute, trumpet, harp), so every instrument can play every key.
"""


KEY_NAMES = {
    "1": "C4", "2": "D4", "3": "E4", "4": "F4", "5": "G4",
    "6": "A4", "7": "B4", "8": "C5", "9": "D5", "0": "E5",
}

SHARP_NAMES = { 
    "1": "Db4", "2": "Eb4", "4": "Gb4", "5": "Ab4",
    "6": "Bb4", "8": "Db5", "9": "Eb5",
}