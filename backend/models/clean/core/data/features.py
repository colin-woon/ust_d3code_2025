"""
Audio Feature Extraction for Deepfake Detection
==============================================

Comprehensive audio feature extraction pipeline optimized for
detecting AI-generated deepfake audio using standard signal processing techniques.

Features extracted:
- MFCC (Mel-frequency cepstral coefficients): 40 features
- Spectral features (centroid, rolloff, bandwidth, ZCR): 4 features  
- Chroma features (pitch class profiles): 12 features
- Spectral contrast (frequency bands): 7 features
- RMS energy: 1 feature
Total: 64 features for optimal CNN input dimensions

Author: QuantumBaes Production Implementation
"""

import numpy as np
import librosa
import torch
from typing import Tuple, Dict, Any, Optional
from pathlib import Path
import warnings

import logging
logger = logging.getLogger(__name__)

# Suppress librosa warnings
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')


class AudioFeatureExtractor:
    """
    High-performance audio feature extraction for deepfake detection.
    
    Extracts 64-dimensional feature vectors optimized for CNN processing
    and deepfake audio classification tasks.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize feature extractor with configuration.
        
        Args:
            config: Feature extraction configuration
        """
        self.sample_rate = config.get('sample_rate', 16000)
        self.n_mfcc = config.get('n_mfcc', 40)
        self.n_fft = config.get('n_fft', 2048)
        self.hop_length = config.get('hop_length', 512)
        self.max_length = config.get('max_length', 400)  # Maximum time frames
        
        # Feature extraction flags
        self.extract_spectral = config.get('extract_spectral', True)
        self.extract_chroma = config.get('extract_chroma', True)
        self.extract_contrast = config.get('extract_contrast', True)
        self.extract_rms = config.get('extract_rms', True)
        
        # Calculate expected feature dimensions
        self.expected_features = self._calculate_feature_dimensions()
        
        logger.info(f"Feature extractor initialized:")
        logger.info(f"  Sample rate: {self.sample_rate} Hz")
        logger.info(f"  MFCC coefficients: {self.n_mfcc}")
        logger.info(f"  Expected features: {self.expected_features}")
        logger.info(f"  Max time frames: {self.max_length}")
    
    def _calculate_feature_dimensions(self) -> int:
        """Calculate total number of features based on configuration"""
        total_features = self.n_mfcc  # MFCC base
        
        if self.extract_spectral:
            total_features += 4  # centroid, rolloff, bandwidth, zcr
        if self.extract_chroma:
            total_features += 12  # chroma features
        if self.extract_contrast:
            total_features += 7   # spectral contrast bands
        if self.extract_rms:
            total_features += 1   # RMS energy
            
        return total_features
    
    def extract_features(self, audio: np.ndarray, sr: Optional[int] = None) -> np.ndarray:
        """
        Extract comprehensive audio features from audio signal.
        
        Args:
            audio: Audio signal as numpy array
            sr: Sample rate (uses default if None)
            
        Returns:
            Feature matrix of shape (n_features, time_frames) or (n_features,) if averaged
        """
        if sr is None:
            sr = self.sample_rate
            
        try:
            # Ensure minimum audio length
            min_length = int(sr * 0.1)  # 0.1 seconds minimum
            if len(audio) < min_length:
                audio = np.pad(audio, (0, min_length - len(audio)), mode='constant')
            
            # Normalize audio
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            
            features_list = []
            
            # 1. MFCC features (40 coefficients)
            mfccs = librosa.feature.mfcc(
                y=audio, sr=sr, n_mfcc=self.n_mfcc, 
                n_fft=self.n_fft, hop_length=self.hop_length
            )
            features_list.append(mfccs)
            
            # 2. Spectral features (4 total)
            if self.extract_spectral:
                spectral_centroids = librosa.feature.spectral_centroid(
                    y=audio, sr=sr, hop_length=self.hop_length
                )
                spectral_rolloff = librosa.feature.spectral_rolloff(
                    y=audio, sr=sr, hop_length=self.hop_length
                )
                spectral_bandwidth = librosa.feature.spectral_bandwidth(
                    y=audio, sr=sr, hop_length=self.hop_length
                )
                zero_crossing_rate = librosa.feature.zero_crossing_rate(
                    audio, hop_length=self.hop_length
                )
                
                features_list.extend([
                    spectral_centroids, spectral_rolloff, 
                    spectral_bandwidth, zero_crossing_rate
                ])
            
            # 3. Chroma features (12 pitch classes)
            if self.extract_chroma:
                chroma = librosa.feature.chroma_stft(
                    y=audio, sr=sr, hop_length=self.hop_length, n_fft=self.n_fft
                )
                features_list.append(chroma)
            
            # 4. Spectral contrast (7 frequency bands)
            if self.extract_contrast:
                spectral_contrast = librosa.feature.spectral_contrast(
                    y=audio, sr=sr, hop_length=self.hop_length, n_fft=self.n_fft
                )
                features_list.append(spectral_contrast)
            
            # 5. RMS energy (1 feature)
            if self.extract_rms:
                rms = librosa.feature.rms(y=audio, hop_length=self.hop_length)
                features_list.append(rms)
            
            # Combine all features
            features = np.vstack(features_list)
            
            # Handle time dimension - pad or truncate to fixed length
            if features.shape[1] < self.max_length:
                # Pad with zeros if too short
                pad_width = self.max_length - features.shape[1]
                features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
            elif features.shape[1] > self.max_length:
                # Truncate if too long
                features = features[:, :self.max_length]
            
            return features
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            # Return zero features as fallback
            return np.zeros((self.expected_features, self.max_length))
    
    def extract_statistical_features(self, audio: np.ndarray, sr: Optional[int] = None) -> np.ndarray:
        """
        Extract optimized statistical features for CNN processing.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            1D feature vector optimized for 2D CNN input
        """
        time_features = self.extract_features(audio, sr)
        
        # Compute enhanced statistics across time dimension
        mean_features = np.mean(time_features, axis=1)
        std_features = np.std(time_features, axis=1)
        min_features = np.min(time_features, axis=1)
        max_features = np.max(time_features, axis=1)
        
        # Combine all statistics for richer representation
        # This gives us 64 * 4 = 256 features, which is 16x16 (perfect for CNN)
        statistical_features = np.concatenate([
            mean_features, std_features, min_features, max_features
        ])
        
        return statistical_features
    
    def extract_cnn_features(self, audio: np.ndarray, sr: Optional[int] = None) -> np.ndarray:
        """
        Extract features optimized for CNN input (square matrix).
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            2D feature matrix ready for CNN processing
        """
        statistical_features = self.extract_statistical_features(audio, sr)
        
        # Reshape to square matrix for CNN input
        # 256 features -> 16x16 matrix (perfect square)
        if len(statistical_features) == 256:
            return statistical_features.reshape(16, 16)
        else:
            # Pad or truncate to 256 features
            if len(statistical_features) < 256:
                padded = np.zeros(256)
                padded[:len(statistical_features)] = statistical_features
                return padded.reshape(16, 16)
            else:
                return statistical_features[:256].reshape(16, 16)


def load_and_extract_features(file_path: str, config: Dict[str, Any], 
                            statistical: bool = True) -> Tuple[np.ndarray, bool]:
    """
    Load audio file and extract features.
    
    Args:
        file_path: Path to audio file
        config: Feature extraction configuration
        statistical: Whether to return statistical (averaged) features
        
    Returns:
        Tuple of (features, success_flag)
    """
    try:
        # Load audio file
        audio, sr = librosa.load(file_path, sr=config.get('sample_rate', 16000))
        
        # Initialize feature extractor
        extractor = AudioFeatureExtractor(config)
        
        # Extract features
        if statistical:
            features = extractor.extract_statistical_features(audio, sr)
        else:
            features = extractor.extract_features(audio, sr)
        
        return features, True
        
    except Exception as e:
        logger.error(f"Failed to process {file_path}: {e}")
        
        # Return zero features as fallback
        extractor = AudioFeatureExtractor(config)
        if statistical:
            features = np.zeros(extractor.expected_features * 2)  # mean + std
        else:
            features = np.zeros((extractor.expected_features, extractor.max_length))
        
        return features, False


def preprocess_audio_batch(file_paths: list, config: Dict[str, Any], 
                          statistical: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batch process multiple audio files for feature extraction.
    
    Args:
        file_paths: List of audio file paths
        config: Feature extraction configuration
        statistical: Whether to extract statistical features
        
    Returns:
        Tuple of (feature_matrix, success_flags)
    """
    features_list = []
    success_flags = []
    
    logger.info(f"Processing {len(file_paths)} audio files...")
    
    for i, file_path in enumerate(file_paths):
        features, success = load_and_extract_features(file_path, config, statistical)
        features_list.append(features)
        success_flags.append(success)
        
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)} files")
    
    # Stack features
    feature_matrix = np.stack(features_list)
    success_array = np.array(success_flags)
    
    logger.info(f"Feature extraction complete:")
    logger.info(f"  Successful: {success_array.sum()}/{len(file_paths)}")
    logger.info(f"  Feature shape: {feature_matrix.shape}")
    
    return feature_matrix, success_array


def validate_features(features: np.ndarray, expected_shape: tuple) -> bool:
    """
    Validate extracted features meet expected specifications.
    
    Args:
        features: Extracted feature array
        expected_shape: Expected feature shape
        
    Returns:
        True if features are valid
    """
    if features.shape != expected_shape:
        logger.warning(f"Feature shape mismatch: {features.shape} != {expected_shape}")
        return False
    
    if np.any(np.isnan(features)) or np.any(np.isinf(features)):
        logger.warning("Features contain NaN or infinite values")
        return False
    
    return True


# Default configuration for 64-feature extraction
DEFAULT_FEATURE_CONFIG = {
    'sample_rate': 16000,
    'n_mfcc': 40,
    'n_fft': 2048,
    'hop_length': 512,
    'max_length': 400,
    'extract_spectral': True,
    'extract_chroma': True,
    'extract_contrast': True,
    'extract_rms': True
}