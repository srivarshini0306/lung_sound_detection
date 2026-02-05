import numpy as np
import scipy.signal as signal


# -------------------------------
# Bandpass Filter (SAFE)
# -------------------------------
def bandpass_filter(x, fs, lowcut=50.0, highcut=2500.0, order=4):
    """
    Safe bandpass filter for lung sounds.
    Prevents invalid digital filter errors.
    """
    nyq = 0.5 * fs

    lowcut = max(lowcut, 1.0)
    highcut = min(highcut, nyq - 1.0)

    low = lowcut / nyq
    high = highcut / nyq

    if low <= 0 or high >= 1 or low >= high:
        # Return raw signal if filter is invalid
        return x

    b, a = signal.butter(order, [low, high], btype="bandpass")
    return signal.filtfilt(b, a, x)


# -------------------------------
# Envelope Extraction
# -------------------------------
def envelope(x, fs, win_ms=50.0):
    """
    RMS envelope of signal.
    Used for breathing-cycle & energy analysis.
    """
    win = int(fs * win_ms / 1000.0)
    win = max(1, win)

    squared = x ** 2
    kernel = np.ones(win) / win

    env = np.sqrt(np.convolve(squared, kernel, mode="same"))
    return env


# -------------------------------
# Energy Metrics
# -------------------------------
def signal_energy(x):
    """
    Total signal energy
    """
    return float(np.sum(x ** 2))


def zero_crossing_rate(x):
    """
    Zero-crossing rate (useful for wheeze detection)
    """
    return float(np.mean(np.abs(np.diff(np.sign(x)))))


# -------------------------------
# Spectral Features
# -------------------------------
def spectral_features(x, fs):
    """
    Spectral centroid & bandwidth
    """
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(2048, len(x)))

    centroid = np.sum(freqs * psd) / (np.sum(psd) + 1e-10)
    bandwidth = np.sqrt(
        np.sum(((freqs - centroid) ** 2) * psd) / (np.sum(psd) + 1e-10)
    )

    return {
        "spectral_centroid_hz": float(centroid),
        "spectral_bandwidth_hz": float(bandwidth)
    }

