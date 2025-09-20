"""
Audio Data Augmentation for Deepfake Detection
==============================================

Robust audio augmentation pipeline with fallback mechanisms
for improved model generalization and class balance handling.

Author: QuantumBaes Production Implementation
"""

import numpy as np
from typing import Optional, Dict, Any, Callable, List
import warnings

import logging
logger = logging.getLogger(__name__)

# Try to import audiomentations for advanced augmentation
try:
    import audiomentations as A
    AUDIOMENTATIONS_AVAILABLE = True
    logger.info("Audiomentations library available for advanced augmentation")
except ImportError:
    AUDIOMENTATIONS_AVAILABLE = False
    logger.warning("Audiomentations not available, using basic augmentation")


class AudioAugmentation:
    """
    Comprehensive audio augmentation pipeline with intelligent fallback handling.
    
    Provides both advanced augmentation (via audiomentations) and basic
    numpy-based fallback augmentation for robustness.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize augmentation pipeline.
        
        Args:
            config: Augmentation configuration dictionary
        """
        self.config = config
        self.sample_rate = config.get('sample_rate', 16000)
        
        # Initialize augmentation pipeline
        self.advanced_pipeline = None
        self.basic_pipeline = None
        
        if AUDIOMENTATIONS_AVAILABLE and not config.get('force_basic', False):
            self.advanced_pipeline = self._create_advanced_pipeline()
        
        if self.advanced_pipeline is None:
            self.basic_pipeline = self._create_basic_pipeline()
            logger.info("Using basic numpy-based augmentation")
        else:
            logger.info("Using advanced audiomentations pipeline")
    
    def _create_advanced_pipeline(self) -> Optional[A.Compose]:
        """Create advanced augmentation pipeline using audiomentations"""
        try:
            augmentations = []
            
            # Gaussian noise
            noise_config = self.config.get('gaussian_noise', {})
            if noise_config.get('probability', 0) > 0:
                augmentations.append(A.AddGaussianNoise(
                    min_amplitude=noise_config.get('min_amplitude', 0.001),
                    max_amplitude=noise_config.get('max_amplitude', 0.01),
                    p=noise_config.get('probability', 0.3)
                ))
            
            # Time stretching
            stretch_config = self.config.get('time_stretch', {})
            if stretch_config.get('probability', 0) > 0:
                augmentations.append(A.TimeStretch(
                    min_rate=stretch_config.get('min_rate', 0.9),
                    max_rate=stretch_config.get('max_rate', 1.1),
                    p=stretch_config.get('probability', 0.3)
                ))
            
            # Pitch shifting
            pitch_config = self.config.get('pitch_shift', {})
            if pitch_config.get('probability', 0) > 0:
                augmentations.append(A.PitchShift(
                    min_semitones=pitch_config.get('min_semitones', -1),
                    max_semitones=pitch_config.get('max_semitones', 1),
                    p=pitch_config.get('probability', 0.3)
                ))
            
            # Time shifting
            shift_config = self.config.get('shift', {})
            if shift_config.get('probability', 0) > 0:
                try:
                    # Try new API first
                    augmentations.append(A.Shift(
                        min_shift=shift_config.get('min_shift', -0.1),
                        max_shift=shift_config.get('max_shift', 0.1),
                        p=shift_config.get('probability', 0.2)
                    ))
                except TypeError:
                    # Fallback to old API
                    augmentations.append(A.Shift(
                        min_fraction=shift_config.get('min_shift', -0.1),
                        max_fraction=shift_config.get('max_shift', 0.1),
                        p=shift_config.get('probability', 0.2)
                    ))
            
            # Gain adjustment
            gain_config = self.config.get('gain', {})
            if gain_config.get('probability', 0) > 0:
                augmentations.append(A.Gain(
                    min_gain_in_db=gain_config.get('min_gain_db', -6),
                    max_gain_in_db=gain_config.get('max_gain_db', 6),
                    p=gain_config.get('probability', 0.2)
                ))
            
            if augmentations:
                return A.Compose(augmentations)
            else:
                return None
                
        except Exception as e:
            logger.warning(f"Failed to create advanced augmentation pipeline: {e}")
            return None
    
    def _create_basic_pipeline(self) -> Dict[str, Callable]:
        """Create basic numpy-based augmentation functions"""
        pipeline = {}
        
        # Gaussian noise
        noise_config = self.config.get('gaussian_noise', {})
        if noise_config.get('probability', 0) > 0:
            pipeline['noise'] = lambda x: self._add_gaussian_noise(x, noise_config)
        
        # Time shifting
        shift_config = self.config.get('shift', {})
        if shift_config.get('probability', 0) > 0:
            pipeline['shift'] = lambda x: self._time_shift(x, shift_config)
        
        # Gain adjustment
        gain_config = self.config.get('gain', {})
        if gain_config.get('probability', 0) > 0:
            pipeline['gain'] = lambda x: self._apply_gain(x, gain_config)
        
        # Frequency masking (basic spectral augmentation)
        mask_config = self.config.get('freq_mask', {})
        if mask_config.get('probability', 0) > 0:
            pipeline['freq_mask'] = lambda x: self._frequency_mask(x, mask_config)
        
        return pipeline
    
    def _add_gaussian_noise(self, audio: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Add gaussian noise to audio signal"""
        if np.random.random() > config.get('probability', 0.3):
            return audio
            
        noise_level = np.random.uniform(
            config.get('min_amplitude', 0.001),
            config.get('max_amplitude', 0.01)
        )
        
        noise = np.random.normal(0, noise_level, audio.shape)
        return audio + noise
    
    def _time_shift(self, audio: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Apply time shifting to audio signal"""
        if np.random.random() > config.get('probability', 0.2):
            return audio
            
        shift_fraction = np.random.uniform(
            config.get('min_shift', -0.1),
            config.get('max_shift', 0.1)
        )
        
        shift_samples = int(len(audio) * shift_fraction)
        
        if shift_samples > 0:
            # Shift right (delay)
            shifted = np.zeros_like(audio)
            shifted[shift_samples:] = audio[:-shift_samples]
        elif shift_samples < 0:
            # Shift left (advance)
            shifted = np.zeros_like(audio)
            shifted[:shift_samples] = audio[-shift_samples:]
        else:
            shifted = audio
            
        return shifted
    
    def _apply_gain(self, audio: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Apply gain adjustment to audio signal"""
        if np.random.random() > config.get('probability', 0.2):
            return audio
            
        gain_db = np.random.uniform(
            config.get('min_gain_db', -6),
            config.get('max_gain_db', 6)
        )
        
        gain_linear = 10 ** (gain_db / 20)
        return audio * gain_linear
    
    def _frequency_mask(self, audio: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
        """Apply frequency domain masking (basic spectral augmentation)"""
        if np.random.random() > config.get('probability', 0.1):
            return audio
            
        # Simple frequency masking by filtering high frequencies
        from scipy import signal
        
        # Design a simple low-pass filter
        nyquist = self.sample_rate / 2
        cutoff_ratio = np.random.uniform(0.3, 0.8)  # Cut between 30-80% of nyquist
        cutoff = nyquist * cutoff_ratio
        
        try:
            # Design butterworth filter
            b, a = signal.butter(4, cutoff / nyquist, btype='low')
            filtered = signal.filtfilt(b, a, audio)
            return filtered
        except:
            # Fallback: return original audio if filtering fails
            return audio
    
    def augment(self, audio: np.ndarray, sample_rate: Optional[int] = None) -> np.ndarray:
        """
        Apply augmentation to audio signal.
        
        Args:
            audio: Input audio signal as numpy array
            sample_rate: Sample rate (uses default if None)
            
        Returns:
            Augmented audio signal
        """
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        # Use advanced pipeline if available
        if self.advanced_pipeline is not None:
            try:
                return self.advanced_pipeline(samples=audio, sample_rate=sample_rate)
            except Exception as e:
                logger.warning(f"Advanced augmentation failed, using basic: {e}")
                # Fallback to basic pipeline
        
        # Apply basic augmentations
        if self.basic_pipeline is not None:
            augmented = audio.copy()
            
            for aug_name, aug_func in self.basic_pipeline.items():
                try:
                    augmented = aug_func(augmented)
                except Exception as e:
                    logger.warning(f"Basic augmentation '{aug_name}' failed: {e}")
                    
            return augmented
        
        # No augmentation available
        return audio
    
    def is_available(self) -> bool:
        """Check if any augmentation pipeline is available"""
        return (self.advanced_pipeline is not None) or (self.basic_pipeline is not None)


class FeatureLevelAugmentation:
    """
    Feature-level augmentation applied to extracted features rather than raw audio.
    
    Useful for lightweight augmentation when audio-level augmentation is too expensive.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize feature-level augmentation.
        
        Args:
            config: Configuration for feature augmentation
        """
        self.config = config
        
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to extracted features.
        
        Args:
            features: Feature matrix of shape (n_features, n_time_frames) or (n_features,)
            
        Returns:
            Augmented features
        """
        augmented = features.copy()
        
        # Feature noise injection
        if self.config.get('feature_noise', {}).get('probability', 0) > 0:
            augmented = self._add_feature_noise(augmented)
        
        # Feature masking
        if self.config.get('feature_mask', {}).get('probability', 0) > 0:
            augmented = self._mask_features(augmented)
        
        # Feature scaling
        if self.config.get('feature_scale', {}).get('probability', 0) > 0:
            augmented = self._scale_features(augmented)
        
        return augmented
    
    def _add_feature_noise(self, features: np.ndarray) -> np.ndarray:
        """Add noise to feature values"""
        noise_config = self.config.get('feature_noise', {})
        
        if np.random.random() > noise_config.get('probability', 0.1):
            return features
            
        noise_std = noise_config.get('noise_std', 0.01)
        noise = np.random.normal(0, noise_std, features.shape)
        
        return features + noise
    
    def _mask_features(self, features: np.ndarray) -> np.ndarray:
        """Randomly mask some feature dimensions"""
        mask_config = self.config.get('feature_mask', {})
        
        if np.random.random() > mask_config.get('probability', 0.05):
            return features
            
        mask_ratio = mask_config.get('mask_ratio', 0.1)
        
        if features.ndim == 1:
            # 1D features
            n_mask = int(len(features) * mask_ratio)
            mask_indices = np.random.choice(len(features), n_mask, replace=False)
            features[mask_indices] = 0
        else:
            # 2D features (n_features, n_time_frames)
            n_mask = int(features.shape[0] * mask_ratio)
            mask_indices = np.random.choice(features.shape[0], n_mask, replace=False)
            features[mask_indices, :] = 0
            
        return features
    
    def _scale_features(self, features: np.ndarray) -> np.ndarray:
        """Apply random scaling to features"""
        scale_config = self.config.get('feature_scale', {})
        
        if np.random.random() > scale_config.get('probability', 0.05):
            return features
            
        scale_factor = np.random.uniform(
            scale_config.get('min_scale', 0.8),
            scale_config.get('max_scale', 1.2)
        )
        
        return features * scale_factor


# Default augmentation configurations
DEFAULT_AUDIO_AUGMENTATION_CONFIG = {
    'sample_rate': 16000,
    'gaussian_noise': {
        'min_amplitude': 0.001,
        'max_amplitude': 0.01,
        'probability': 0.3
    },
    'time_stretch': {
        'min_rate': 0.9,
        'max_rate': 1.1,
        'probability': 0.2
    },
    'pitch_shift': {
        'min_semitones': -1,
        'max_semitones': 1,
        'probability': 0.2
    },
    'shift': {
        'min_shift': -0.1,
        'max_shift': 0.1,
        'probability': 0.2
    },
    'gain': {
        'min_gain_db': -6,
        'max_gain_db': 6,
        'probability': 0.2
    }
}

DEFAULT_FEATURE_AUGMENTATION_CONFIG = {
    'feature_noise': {
        'noise_std': 0.01,
        'probability': 0.1
    },
    'feature_mask': {
        'mask_ratio': 0.05,
        'probability': 0.05
    },
    'feature_scale': {
        'min_scale': 0.95,
        'max_scale': 1.05,
        'probability': 0.05
    }
}