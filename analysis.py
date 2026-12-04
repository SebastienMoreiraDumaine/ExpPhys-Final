import os
import re
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from synth import build_wave

SAMPLE_DIR = "samples"

NOTE_INDEX = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5,
              "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11,
              "C#": 1, "D#": 3, "F#": 6, "G#": 8, "A#": 10}

def load_sample(filename):
    path = os.path.join(SAMPLE_DIR, filename)
    data, sample_rate = sf.read(path)
    if len(data.shape) > 1:
        data = data.mean(axis=1)  # Convert to mono by averaging channels
    return data, sample_rate

def note_to_freq(note):
    name = note[:-1]                  # 'Db4' -> 'Db'
    octave = int(note[-1])            # 'Db4' -> 4
    m = 12 * (octave + 1) + NOTE_INDEX[name]
    return 440 * 2 ** ((m - 69) / 12)


def plot_wave(filename):
    data, sample_rate = load_sample(filename)
    n = len(data)
    tn = np.arange(n) / sample_rate
    plt.plot(tn, data, linewidth=0.5)
    plt.title(f"Waveform of {filename}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.show()

#plot_wave("Piano.mf.C4.aiff")
#plot_wave("Piano.ff.C4.aiff")
#plot_wave("Piano.pp.C4.aiff")

#plot_periods("Piano.mf.C4.aiff")
#plot_periods("Piano.ff.C4.aiff")
#plot_periods("Piano.pp.C4.aiff")

#plot_wave("Piano.mf.G4.aiff")
#plot_wave("Piano.ff.G4.aiff")
#plot_wave("Piano.pp.G4.aiff")

#plot_periods("Piano.mf.G4.aiff")
#plot_periods("Piano.ff.G4.aiff")
#plot_periods("Piano.pp.G4.aiff")

#plot_wave("Piano.mf.Db4.aiff")
#plot_wave("Piano.ff.Db4.aiff")
#plot_wave("Piano.pp.Db4.aiff")

#plot_periods("Piano.mf.Db4.aiff")
#plot_periods("Piano.ff.Db4.aiff")
#plot_periods("Piano.pp.Db4.aiff")



def envelope(data, sample_rate, window=0.02):
    #RMS envelope: cut the signal into windows of `window` seconds and
    #compute the root-mean-square amplitude of each one.
    #Returns (t_env, env): the centre time and RMS value of each window."""
    w = int(window * sample_rate)              # samples per window
    n_windows = len(data) // w                 # whole windows only
    frames = data[:n_windows * w].reshape(n_windows, w)   # one row per window
    env = np.sqrt(np.mean(frames**2, axis=1))  # RMS of each row
    t_env = (np.arange(n_windows) + 0.5) * w / sample_rate
    return t_env, env


def fit_decay(t_env, env, mask):
    """Fit env = A exp(-t/tau) on the points selected by `mask`.
    Taking the log makes it a straight line: ln(env) = ln(A) - t/tau."""
    slope, intercept = np.polyfit(t_env[mask], np.log(env[mask]), 1)
    tau = -1 / slope
    return tau, slope, intercept


def analyze_decay(filename, window=0.02, split_db=-20, t_max=None):
    """Plot the envelope (linear and dB), find the noise floor,
    and fit the two decay stages of the note."""
    data, sample_rate = load_sample(filename)
    tn = np.arange(len(data)) / sample_rate
    t_env, env = envelope(data, sample_rate, window)

    # peak of the envelope = end of the attack
    i_peak = np.argmax(env)
    t_peak = t_env[i_peak]

    # noise floor: median RMS of the tail (skip the last second, it fades out)
    tail = (t_env > t_env[-1] - 5) & (t_env < t_env[-1] - 1)
    noise = np.median(env[tail])

    # envelope in dB relative to its peak (0 dB = loudest moment)
    env_db = 20 * np.log10(np.maximum(env, 1e-12) / env[i_peak])   # 1e-12 avoids log(0) in digital silence
    noise_db = 20 * np.log10(noise / env[i_peak])

    # usable part of the decay: after the peak and > 6 dB above the noise
    idx = np.arange(len(env))
    above_noise = env > 2 * noise
    i_end = i_peak + np.argmax(~above_noise[i_peak:])   # first point lost in noise

    # stage 1: from the peak down to split_db; stage 2: from split_db to the noise
    i_split = i_peak + np.argmax(env_db[i_peak:] < split_db)
    stage1 = (idx > i_peak) & (idx < min(i_split, i_end))
    stage2 = (idx >= i_split) & (idx < i_end)

    # attack time: 10% -> 100% of the peak (with a short window for resolution)
    t_fine, env_fine = envelope(data, sample_rate, 0.002)
    i_pk_fine = np.argmax(env_fine)
    i_10 = np.where(env_fine[:i_pk_fine] < 0.1 * env_fine[i_pk_fine])[0][-1]
    attack = t_fine[i_pk_fine] - t_fine[i_10]

    print(f"{filename}")
    print(f"  peak RMS amplitude : {env[i_peak]:.4f} at t = {t_peak:.2f} s")
    print(f"  attack (10->100 %) : {attack*1000:.0f} ms")
    print(f"  noise floor        : {noise_db:.1f} dB  -> usable decay = {t_env[i_end]-t_peak:.1f} s")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.suptitle(f"{filename}: amplitude envelope")

    # top: waveform + envelope (linear)
    ax1.plot(tn, data, color="lightgray", linewidth=0.5, label="waveform")
    ax1.plot(t_env, env, color="C0", label=f"RMS envelope ({window*1000:.0f} ms windows)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude (fraction of full scale)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # bottom: envelope in dB + fits
    ax2.plot(t_env, env_db, color="C0", label="envelope")
    ax2.axhline(noise_db, color="gray", linestyle="--", label="noise floor")
    for stage, color, name in [(stage1, "C1", "stage 1"), (stage2, "C3", "stage 2")]:
        if stage.sum() > 5:                    # need enough points to fit
            tau, slope, intercept = fit_decay(t_env, env, stage)
            fit_db = 20 * np.log10(np.exp(intercept + slope * t_env[stage]) / env[i_peak])
            ax2.plot(t_env[stage], fit_db, color=color, linewidth=3, alpha=0.7,
                     label=f"{name}: tau = {tau:.2f} s")
            print(f"  {name} decay time   : tau = {tau:.2f} s")
        else:
            print(f"  {name}             : not enough signal above the noise")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Level (dB relative to peak)")
    ax2.set_ylim(noise_db - 10, 3)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    if t_max is None:
        t_max = t_env[i_end] + 1               # show a bit past the noise point
    ax1.set_xlim(0, t_max)
    ax2.set_xlim(0, t_max)

    plt.tight_layout()
    plt.show()


#analyze_decay("Piano.ff.C4.aiff")
#analyze_decay("Piano.mf.C4.aiff")
#analyze_decay("Piano.pp.C4.aiff")
#analyze_decay("Piano.ff.G4.aiff")
#analyze_decay("Piano.mf.G4.aiff")
#analyze_decay("Piano.pp.G4.aiff")

#analyze_decay("Piano.mf.D4.aiff")
#analyze_decay("Piano.mf.E4.aiff")
#analyze_decay("Piano.mf.B4.aiff")
#analyze_decay("Piano.mf.A4.aiff")
#analyze_decay("Piano.mf.C5.aiff")
#analyze_decay("Piano.mf.D5.aiff")

def plot_shape_evolution(filename, levels=(0.020, 0.004), n_periods=5):
    data, sample_rate = load_sample(filename)
    tn = np.arange(len(data)) / sample_rate

    note = filename.split(".")[-2]        # 'Piano.ff.C4.aiff' -> 'C4'
    T = 1 / note_to_freq(note)            # period
    w = int(T * sample_rate)              # samples in one period

    # peak envelope: max |y| in each period-long window
    n_win = len(data) // w
    peak_env = np.max(np.abs(data[:n_win * w].reshape(n_win, w)), axis=1)
    t_win = np.arange(n_win) * w / sample_rate
    i_peak = np.argmax(peak_env)

    # start times: near the strike, then the first moment below each level
    starts = [("near the strike", t_win[i_peak] + 0.1)]
    for level in levels:
        below = peak_env[i_peak:] < level
        if not below.any():
            print(f"Amplitude never drops below {level} -- skipped")
            continue
        i = i_peak + np.argmax(below)
        starts.append((f"amplitude ~ {level}", t_win[i]))

    n_samp = int(n_periods * T * sample_rate)
    fig, axes = plt.subplots(len(starts), 1, figsize=(10, 3 * len(starts)), squeeze=False)
    fig.suptitle(f"{filename}: wave shape as the note decays ({n_periods} periods)")

    for k, (label, t_start) in enumerate(starts):
        ax = axes[k, 0]
        i0 = int(t_start * sample_rate)
        seg = data[i0:i0 + n_samp]
        ax.plot(tn[i0:i0 + n_samp], seg, color=f"C{k}")
        ax.set_title(f"{label}: t = {t_start:.2f} s, max |y| = {np.max(np.abs(seg)):.4f}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

#plot_shape_evolution("Piano.ff.C4.aiff")

def power_spectrum(filename, t_offset=0.05, duration=0.5, t_start=None, plot=True):
    """FFT of a windowed segment of the note.
    t_start = None: start t_offset after the loudest point (piano).
    For sustained notes (violin), pass a time in the steady middle of the note.
    Returns (freqs, power, amps): frequency axis (Hz), |c|^2, and amplitudes."""
    data, sample_rate = load_sample(filename)

    # 1. pick the segment
    if t_start is None:
        i_peak = np.argmax(np.abs(data))
        i_start = i_peak + int(t_offset * sample_rate)
    else:
        i_start = int(t_start * sample_rate)
    N = int(duration * sample_rate)
    segment = data[i_start:i_start + N]
    if len(segment) < N:
        raise ValueError(f"{filename}: segment runs past the end of the file")

    # 2. window it
    window = np.hanning(N)
    segment_w = segment * window

    # 3. FFT (positive frequencies only) and the matching frequency axis
    c = np.fft.rfft(segment_w)
    freqs = np.fft.rfftfreq(N, d=1/sample_rate)

    # 4. power and real amplitudes
    power = np.abs(c)**2
    amps = 2 * np.abs(c) / np.sum(window)

    if plot:
        power_db = 10 * np.log10(power / np.max(power) + 1e-20)
        plt.plot(freqs, power_db, linewidth=0.8)
        plt.xlim(0, 10000)
        plt.ylim(-80, 5)
        plt.title(f"{filename}: power spectrum ({duration} s, Δf = {1/duration:.1f} Hz)")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Power (dB relative to max)")
        plt.grid(True, alpha=0.3)
        plt.show()

    return freqs, power, amps

def find_harmonics(freqs, amps, f0, n_harmonics=20, search=0.25, min_db=-60):
    f_n = []
    A_n = []
    spacing = f0                       # first guess: harmonics at n * f0

    for n in range(1, n_harmonics + 1):
        center = n * spacing           # predicted position of harmonic n

        # indices of the frequencies inside the search window
        in_window = np.where(np.abs(freqs - center) < search * f0)[0]

        # index (in the full array) of the highest peak inside the window
        i_best = in_window[np.argmax(amps[in_window])]

        # stop if this harmonic is lost in the noise
        if n > 1:
            level_db = 20 * np.log10(amps[i_best] / A_n[0])
            if level_db < min_db:
                break

        f_n.append(freqs[i_best])
        A_n.append(amps[i_best])
        spacing = freqs[i_best] / n

    return np.array(f_n), np.array(A_n)


power_spectrum("Piano.mf.C4.aiff")

filename = "Piano.mf.C4.aiff"
f0 = note_to_freq(filename.split(".")[-2])
freqs, power, amps = power_spectrum(filename, plot=False)
f_n, A_n = find_harmonics(freqs, amps, f0)

for n in range(len(f_n)):
    print(f"n={n+1:2d}  f={f_n[n]:7.1f} Hz  ratio={f_n[n]/((n+1)*f0):.4f}  "
      f"level={20*np.log10(A_n[n]/A_n[0]):6.1f} dB")
KEYBOARD_NOTES = ["C4", "Db4", "D4", "Eb4", "E4", "F4", "Gb4", "G4", "Ab4", 
                  "A4", "Bb4", "B4", "C5", "Db5", "D5", "Eb5", "E5"]


# Violin

def note_from_filename(filename):
    """Find the piece of the filename that looks like a note, e.g. 'C4' or 'Db5'.
    Works for 'Piano.mf.C4.aiff' and 'Violin.arco.ff.sulG.C4.stereo.aif'."""
    for part in filename.split("."):
        if re.fullmatch(r"[A-G][b#]?\d", part):
            return part
    raise ValueError(f"No note found in {filename}")


def instrument_files(prefix):
    """All sample files starting with `prefix` (e.g. 'Violin' or 'Piano.mf'),
    sorted from lowest to highest note."""
    files = [f for f in os.listdir(SAMPLE_DIR) if f.startswith(prefix)]
    return sorted(files, key=lambda f: note_to_freq(note_from_filename(f)))


def plot_periods(filename, n_periods=5, t_start=None):
    data, sample_rate = load_sample(filename)
    tn = np.arange(len(data)) / sample_rate

    note = note_from_filename(filename)
    f0 = note_to_freq(note)
    T = 1 / f0

    if t_start is None:
        i_peak = np.argmax(np.abs(data))
        t_start = tn[i_peak] + 0.1

    i_start = int(t_start * sample_rate)
    i_end = i_start + int(n_periods * T * sample_rate)

    plt.plot(tn[i_start:i_end], data[i_start:i_end])
    plt.title(f"{filename}: {n_periods} periods (f0 = {f0:.1f} Hz, T = {T*1000:.2f} ms)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    plt.show()


#plot_periods("Violin.arco.ff.sulG.C4.stereo.aif", t_start=0.8)
#plot_periods("Violin.arco.ff.sulG.D4.stereo.aif", t_start=0.8)
#plot_periods("Violin.arco.ff.sulG.E4.stereo.aif", t_start=0.8)

#plot_wave("Violin.arco.ff.sulG.C4.stereo.aif")
#plot_wave("Violin.arco.ff.sulG.D4.stereo.aif")
#plot_wave("Violin.arco.ff.sulG.E4.stereo.aif")



def analyze_sustain(filename, window=0.02, t_max=None):
    """Envelope analysis for bowed / blown (sustained) notes.
    Measures the attack, the sustain (level, steadiness, swell) and fits
    the release decay after the player stops."""
    data, sample_rate = load_sample(filename)
    tn = np.arange(len(data)) / sample_rate
    t_env, env = envelope(data, sample_rate, window)
    idx = np.arange(len(env))

    # 1. onset: first moment above 10 % of the loudest point
    i_on = np.argmax(env > 0.1 * np.max(env))

    # 2. attack: 10 % -> 90 % of the level reached in the first 0.5 s
    #    (the player may keep swelling afterwards; that is not the attack)
    early = (idx >= i_on) & (t_env < t_env[i_on] + 0.5)
    early_level = np.max(env[early])
    i_10 = np.argmax(env > 0.1 * early_level)
    i_90 = np.argmax(env > 0.9 * early_level)
    attack = t_env[i_90] - t_env[i_10]

    # 3. sustain level: median of the loud part; release starts at the last
    #    moment the note is still above 50 % of it
    sustain_level = np.median(env[env > 0.5 * np.max(env)])
    i_rel = np.where(env > 0.5 * sustain_level)[0][-1]
    sustain = (idx >= i_90) & (idx < i_rel)

    # steadiness (% fluctuation) and swell (dB per second, from a straight-line fit)
    fluctuation = 100 * np.std(env[sustain]) / np.mean(env[sustain])
    env_db = 20 * np.log10(np.maximum(env, 1e-12) / sustain_level)
    swell = np.polyfit(t_env[sustain], env_db[sustain], 1)[0]

    # 4. release decay: fit from the release start down to -40 dB
    #    (Iowa files end in digital silence, so there is no noise floor to measure)
    after = env_db[i_rel:] < -40
    i_end = i_rel + np.argmax(after) if after.any() else len(env) - 1
    release = (idx >= i_rel) & (idx <= i_end)
    tau_rel, slope, intercept = fit_decay(t_env, env, release)

    print(f"{filename}")
    print(f"  sustain level      : {sustain_level:.3f} (RMS)")
    print(f"  attack (10->90 %)  : {attack*1000:.0f} ms")
    print(f"  sustain            : {t_env[i_rel] - t_env[i_90]:.2f} s, "
          f"fluctuation = {fluctuation:.1f} %, swell = {swell:+.1f} dB/s")
    print(f"  release decay      : tau = {tau_rel*1000:.0f} ms")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.suptitle(f"{filename}: sustained-note envelope")

    # top: waveform + envelope with attack / sustain / release shaded
    ax1.plot(tn, data, color="lightgray", linewidth=0.5, label="waveform")
    ax1.plot(t_env, env, color="C0", label="RMS envelope")
    ax1.axhline(sustain_level, color="C2", linestyle="--", label="sustain level")
    ax1.axvspan(t_env[i_10], t_env[i_90], color="C1", alpha=0.2, label="attack")
    ax1.axvspan(t_env[i_90], t_env[i_rel], color="C2", alpha=0.1, label="sustain")
    ax1.axvspan(t_env[i_rel], t_env[i_end], color="C3", alpha=0.2, label="release")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude (fraction of full scale)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # bottom: envelope in dB with the swell and release fits
    swell_fit = np.polyval(np.polyfit(t_env[sustain], env_db[sustain], 1), t_env[sustain])
    rel_fit = 20 * np.log10(np.exp(intercept + slope * t_env[release]) / sustain_level)
    ax2.plot(t_env, env_db, color="C0", label="envelope")
    ax2.plot(t_env[sustain], swell_fit, color="C2", linewidth=3, alpha=0.7,
             label=f"sustain swell: {swell:+.1f} dB/s")
    ax2.plot(t_env[release], rel_fit, color="C3", linewidth=3, alpha=0.7,
             label=f"release: tau = {tau_rel*1000:.0f} ms")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Level (dB relative to sustain)")
    ax2.set_ylim(-60, 10)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    if t_max is None:
        t_max = t_env[i_end] + 0.3
    ax1.set_xlim(0, t_max)
    ax2.set_xlim(0, t_max)

    plt.tight_layout()
    plt.show()

    return {"attack": attack, "sustain_level": sustain_level,
            "fluctuation": fluctuation, "swell": swell, "tau_release": tau_rel}

def get_profile(filename, t_start=None, **kwargs):
    """Measure a sample's timbre: returns (ratios, rel_amps) = (f_n/f_1, A_n/A_1).
    t_start goes to power_spectrum, any other setting goes to find_harmonics."""
    f0 = note_to_freq(note_from_filename(filename))
    freqs, power, amps = power_spectrum(filename, t_start=t_start, plot=False)
    f_n, A_n = find_harmonics(freqs, amps, f0, **kwargs)
    return f_n / f_n[0], A_n / A_n[0]


def build_profiles(prefix, t_start=None, **kwargs):
    """Measure the profile of every keyboard note for one instrument.
    prefix: start of the filenames, e.g. 'Piano.mf' or 'Violin'.
    Notes with no sample borrow the profile of the nearest measured note.
    Returns {note: (ratios, rel_amps)}."""
    # which keyboard notes have a sample?
    files = {note_from_filename(f): f for f in instrument_files(prefix)}

    profiles = {}
    for note in KEYBOARD_NOTES:
        if note in files:
            profiles[note] = get_profile(files[note], t_start=t_start, **kwargs)
            print(f"{note:>4}: {len(profiles[note][0]):2d} harmonics")

    # fill the gaps with the nearest measured note (by frequency)
    measured = list(profiles)
    for note in KEYBOARD_NOTES:
        if note not in profiles:
            nearest = min(measured, key=lambda m: abs(note_to_freq(m) - note_to_freq(note)))
            profiles[note] = profiles[nearest]
            print(f"{note:>4}: no sample -> borrowing {nearest}")

    # keep the keyboard order
    return {note: profiles[note] for note in KEYBOARD_NOTES}


def save_instruments(instruments, path="instruments.py"):
    """Write the profiles to a Python file so main.py can import them
    without needing the samples or doing any FFTs."""
    with open(path, "w") as file:
        file.write('"""\ninstruments.py - measured timbre profiles '
                   '(generated by analysis.py, do not edit by hand).\n\n'
                   'Each note maps to (ratios, rel_amps):\n'
                   '    ratios   = f_n / f_1  (harmonic frequency ratios, includes inharmonicity)\n'
                   '    rel_amps = A_n / A_1  (harmonic amplitudes relative to the fundamental)\n"""\n\n')
        for name, profiles in instruments.items():
            file.write(f"{name} = {{\n")
            for note, (ratios, rel_amps) in profiles.items():
                r = [round(float(x), 4) for x in ratios]
                a = [round(float(x), 4) for x in rel_amps]
                file.write(f'    "{note}": ({r},\n           {a}),\n')
            file.write("}\n\n")
    print(f"Saved {', '.join(instruments)} to {path}")


piano = build_profiles("Piano.mf")
violin = build_profiles("Violin", t_start=0.5, n_harmonics=40)
save_instruments({"PIANO": piano, "VIOLIN": violin})


