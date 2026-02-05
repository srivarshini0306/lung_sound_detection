import numpy as np
import librosa
from typing import Tuple

def load_wav(path, target_fs=22050) -> Tuple[int, np.ndarray]:
    """
    Load lung sound WAV file, convert to mono float32, resample.
    """
    y, sr = librosa.load(path, sr=target_fs, mono=True)
    y = y.astype(np.float32)
    return sr, y
