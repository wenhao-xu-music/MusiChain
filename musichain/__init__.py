"""
MusiChain: A Chained Memory Network for Music Genre Classification.

This package provides the official implementation of MusiChain, a chained memory
network that processes mel-spectrograms through sequential memory blocks with
temporal memory fusion for robust music genre classification.

Main components:
    - AdaptiveTokenSummarizer: Content-aware token summarization (Section 3.3)
    - ChainedMemory: Cyclic chained memory structure (Section 3.1)
    - TemporalMemoryFusion: Adjacent block fusion via cross-attention (Section 3.2)
    - MusicAwareEncoder: Frequency-biased Transformer encoder (Section 3.4)
    - MusiChain: Full model integrating all components (Algorithm 1)
    - AudioPreprocessor: Mel-spectrogram extraction and segmentation
"""

from .token_summarizer import AdaptiveTokenSummarizer
from .chained_memory import ChainedMemory
from .temporal_memory_fusion import TemporalMemoryFusion
from .music_aware_encoder import MusicAwareEncoder
from .musichain_model import MusiChain
from .audio_preprocessing import AudioPreprocessor

__all__ = [
    "AdaptiveTokenSummarizer",
    "ChainedMemory",
    "TemporalMemoryFusion",
    "MusicAwareEncoder",
    "MusiChain",
    "AudioPreprocessor",
]
