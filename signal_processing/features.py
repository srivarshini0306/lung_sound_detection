import numpy as np
import scipy.signal as signal

# ---------------- BREATH DETECTION ----------------
def detect_breath_cycles(env, fs):
    peaks, _ = signal.find_peaks(
        env,
        distance=int(0.8 * fs),
        prominence=np.std(env)
    )
    return peaks


def compute_breathing_rate(peaks, fs):
    if len(peaks) < 2:
        return None
    intervals = np.diff(peaks) / fs
    return 60.0 / np.mean(intervals)


# ---------------- SPECTRAL FEATURES ----------------
def band_energy(x, fs, band):
    f, Pxx = signal.welch(x, fs, nperseg=2048)
    idx = (f >= band[0]) & (f <= band[1])
    total = np.trapz(Pxx, f)
    band_e = np.trapz(Pxx[idx], f[idx])
    return 100 * band_e / (total + 1e-12)


def spectral_centroid(x, fs):
    f, Pxx = signal.welch(x, fs)
    return float(np.sum(f * Pxx) / (np.sum(Pxx) + 1e-12))


# ---------------- ADVENTITIOUS SOUNDS ----------------
def wheeze_index(x, fs):
    return band_energy(x, fs, (400, 1600))


def crackle_index(x, fs):
    return band_energy(x, fs, (100, 400))


# ---------------- SIGNAL QUALITY ----------------
def estimate_snr(x):
    signal_power = np.mean(x**2)
    noise_power = np.var(x - signal.medfilt(x, 11))
    return 10 * np.log10(signal_power / (noise_power + 1e-12))

