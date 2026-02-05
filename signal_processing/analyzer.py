import numpy as np
import librosa

from .preprocessing import bandpass_filter, envelope
from .features import (
    detect_breath_cycles,
    compute_breathing_rate,
    band_energy,
    spectral_centroid,
    wheeze_index,
    crackle_index,
    estimate_snr
)
from .visualizer import plot_results


class LungSoundAnalyzer:
    def __init__(self, wav_path, target_fs=4000):
        self.wav_path = wav_path
        self.target_fs = target_fs
        self._last_results = None

    def analyze(self):
        # Load audio
        y, fs = librosa.load(self.wav_path, sr=self.target_fs)
        y = y - np.mean(y)

        # Signal processing
        filtered = bandpass_filter(y, fs)
        env = envelope(filtered, fs)

        # Breath detection
        peaks = detect_breath_cycles(env, fs)
        breathing_rate = compute_breathing_rate(peaks, fs)

        # Metrics
        results = {
            "file": self.wav_path,
            "fs": fs,
            "duration_s": len(y) / fs,
            "breaths_detected": int(len(peaks)),
            "breathing_rate": breathing_rate,
            "SNR_dB": estimate_snr(filtered),
            "spectral": {
                "low_band_energy_%": band_energy(filtered, fs, (50, 400)),
                "mid_band_energy_%": band_energy(filtered, fs, (400, 1600)),
                "high_band_energy_%": band_energy(filtered, fs, (1600, 2500)),
                "spectral_centroid_hz": spectral_centroid(filtered, fs),
            },
            "adventitious": {
                "wheeze_index_%": wheeze_index(filtered, fs),
                "crackle_index_%": crackle_index(filtered, fs),
            },
            "_data": {
                "raw": y,
                "filtered": filtered,
                "envelope": env,
                "peaks": peaks,
            },
        }

        self._last_results = results
        return results

    def plot_all(self):
        """
        Plot lung sound analysis results (similar to heart analyzer).
        """
        if self._last_results is None:
            raise RuntimeError("Run analyze() before plot_all().")

        data = self._last_results["_data"]
        plot_results(data, self._last_results["fs"])


