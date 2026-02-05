import numpy as np
import librosa
from config import SAMPLE_RATE, N_MFCC, CLASSES


class LungSoundClassifier:
    def __init__(self, model):
        """
        Initialize lung sound classifier with pre-trained GRU model.
        """
        self.model = model

    def extract_features(self, y, sr):
        """
        Extract MFCC features from lung sound.
        Uses mean pooling across time.
        """
        # Optional augmentation (same as training)
        y = librosa.effects.time_stretch(y, rate=1.2)

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=N_MFCC
        )

        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled

    def prepare_input(self, mfcc_scaled):
        """
        Reshape features for GRU input.
        Expected shape: (batch, timesteps, features)
        """
        X_input = np.expand_dims(mfcc_scaled, axis=0)  # (1, 52)
        X_input = np.expand_dims(X_input, axis=1)      # (1, 1, 52)
        return X_input

    def predict(self, y, sr):
        """
        Full pipeline:
        - Extract MFCC
        - Prepare GRU input
        - Predict lung disease

        Returns:
        predicted_label, confidence, raw_scores
        """
        features = self.extract_features(y, sr)
        X_input = self.prepare_input(features)

        preds = self.model.predict(X_input)
        preds = np.squeeze(preds)  # (5,)

        class_index = int(np.argmax(preds))
        confidence = float(preds[class_index])
        label = CLASSES[class_index]

        return label, confidence, preds
