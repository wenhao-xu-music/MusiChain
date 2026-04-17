"""
Audio preprocessing utilities for MusiChain.

Handles loading, resampling, mel-spectrogram extraction, normalization, and
temporal segmentation of audio clips for the GTZAN dataset (or similar).

Default parameters match the paper:
    - Sample rate: 22 050 Hz
    - Mel bins: 128
    - Hop length: 512
    - FFT size: 2048
    - Normalization: per-frequency-bin zero mean, unit variance
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class AudioConfig:
    """Configuration for audio preprocessing.

    Attributes:
        sample_rate: Target sample rate in Hz.
        n_mels: Number of mel-frequency bins F.
        n_fft: FFT window size.
        hop_length: Hop length for STFT.
        segment_length: Number of time frames per segment L_s.
        normalize: Whether to apply per-bin normalization.
    """
    sample_rate: int = 22_050
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    segment_length: int = 64
    normalize: bool = True


class AudioPreprocessor:
    """Load audio, compute mel-spectrogram, normalize, and segment.

    This class uses *torchaudio* when available, falling back to *librosa*.
    All heavy computation is NumPy/Torch-based and device-agnostic.

    Args:
        config: An ``AudioConfig`` instance (uses defaults if omitted).

    Example::

        preprocessor = AudioPreprocessor()
        segments = preprocessor.from_file("blues.00000.wav")
        # segments: Tensor of shape (N, L_s, 128)

    Reference:
        Section 4.1 — "Each 30-second clip is resampled at 22 050 Hz and
        converted to a 128-bin mel-spectrogram."
    """

    def __init__(self, config: Optional[AudioConfig] = None):
        self.cfg = config or AudioConfig()
        self._backend: Optional[str] = None
        self._mel_transform = None
        self._init_backend()

    # ------------------------------------------------------------------
    # Backend initialization
    # ------------------------------------------------------------------

    def _init_backend(self) -> None:
        """Detect available audio backend (torchaudio preferred)."""
        try:
            import torchaudio  # noqa: F401
            self._backend = "torchaudio"
        except ImportError:
            try:
                import librosa  # noqa: F401
                self._backend = "librosa"
            except ImportError:
                raise ImportError(
                    "Either torchaudio or librosa is required. "
                    "Install via: pip install torchaudio  OR  pip install librosa"
                )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_audio(self, path: str) -> Tuple[torch.Tensor, int]:
        """Load and resample an audio file.

        Args:
            path: Path to the audio file.

        Returns:
            (waveform, sample_rate) where waveform is (1, num_samples).
        """
        if self._backend == "torchaudio":
            import torchaudio

            waveform, sr = torchaudio.load(path)
            # Mix to mono
            if waveform.size(0) > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            # Resample if needed
            if sr != self.cfg.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.cfg.sample_rate)
                waveform = resampler(waveform)
            return waveform, self.cfg.sample_rate
        else:
            import librosa

            y, sr = librosa.load(path, sr=self.cfg.sample_rate, mono=True)
            waveform = torch.from_numpy(y).unsqueeze(0)  # (1, num_samples)
            return waveform, self.cfg.sample_rate

    # ------------------------------------------------------------------
    # Mel-spectrogram
    # ------------------------------------------------------------------

    def compute_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute log-mel spectrogram.

        Args:
            waveform: Audio tensor of shape (1, num_samples).

        Returns:
            mel: Tensor of shape (T, F) where F = n_mels.
        """
        if self._backend == "torchaudio":
            import torchaudio

            if self._mel_transform is None:
                self._mel_transform = torchaudio.transforms.MelSpectrogram(
                    sample_rate=self.cfg.sample_rate,
                    n_fft=self.cfg.n_fft,
                    hop_length=self.cfg.hop_length,
                    n_mels=self.cfg.n_mels,
                )
            mel = self._mel_transform(waveform)       # (1, F, T)
            mel = torch.log1p(mel)                     # log(1 + mel)
            mel = mel.squeeze(0).transpose(0, 1)       # (T, F)
        else:
            import librosa

            y = waveform.squeeze(0).numpy()
            S = librosa.feature.melspectrogram(
                y=y,
                sr=self.cfg.sample_rate,
                n_fft=self.cfg.n_fft,
                hop_length=self.cfg.hop_length,
                n_mels=self.cfg.n_mels,
            )
            mel = torch.from_numpy(np.log1p(S).T).float()  # (T, F)

        return mel

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_per_bin(mel: torch.Tensor) -> torch.Tensor:
        """Zero-mean, unit-variance normalization per frequency bin.

        Args:
            mel: (T, F) mel-spectrogram.

        Returns:
            Normalized mel-spectrogram of the same shape.
        """
        mean = mel.mean(dim=0, keepdim=True)
        std = mel.std(dim=0, keepdim=True).clamp(min=1e-8)
        return (mel - mean) / std

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def segment(self, mel: torch.Tensor) -> torch.Tensor:
        """Split mel-spectrogram into N non-overlapping segments.

        Args:
            mel: (T, F) mel-spectrogram.

        Returns:
            segments: (N, L_s, F) tensor where N = T // L_s.
        """
        L_s = self.cfg.segment_length
        N = mel.size(0) // L_s
        mel = mel[: N * L_s, :]
        return mel.reshape(N, L_s, -1)

    # ------------------------------------------------------------------
    # End-to-end pipeline
    # ------------------------------------------------------------------

    def from_file(self, path: str) -> torch.Tensor:
        """Full pipeline: load → mel → normalize → segment.

        Args:
            path: Path to audio file.

        Returns:
            segments: (N, L_s, F) tensor ready for batching.
        """
        waveform, _ = self.load_audio(path)
        mel = self.compute_mel_spectrogram(waveform)
        if self.cfg.normalize:
            mel = self.normalize_per_bin(mel)
        return self.segment(mel)

    def from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Pipeline from raw waveform tensor: mel → normalize → segment.

        Args:
            waveform: (1, num_samples) or (num_samples,) tensor.

        Returns:
            segments: (N, L_s, F) tensor.
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.compute_mel_spectrogram(waveform)
        if self.cfg.normalize:
            mel = self.normalize_per_bin(mel)
        return self.segment(mel)
