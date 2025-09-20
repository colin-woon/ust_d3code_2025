"""
Data Loading and Dataset Management
=================================

Efficient data loading pipeline for audio deepfake detection
with support for class balancing, augmentation, and caching.

Author: QuantumBaes Production Implementation
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import pickle
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from .features import load_and_extract_features, AudioFeatureExtractor
from .augmentation import AudioAugmentation

import logging
logger = logging.getLogger(__name__)


def _get_optimized_dataloader_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Get hardened DataLoader configuration optimized for M1 Pro CPU performance.
    
    Args:
        config: Original configuration
        
    Returns:
        Optimized DataLoader configuration
    """
    import os
    cpu_count = os.cpu_count()
    
    # HARDENED: Force aggressive settings for maximum M1 Pro performance
    optimized_config = {
        'batch_size': max(config.get('batch_size', 512), 512),  # Force minimum 512
        'num_workers': cpu_count,  # Force all CPU cores
        'pin_memory': False,  # Always False for CPU-only training
        'persistent_workers': True,  # Always persistent workers
        'prefetch_factor': 8,  # Maximum prefetch for unified memory
        'drop_last_train': True,  # Consistent batching for training
        'drop_last_val': False,  # Keep all validation samples
    }
    
    logger.info(f"🚀 HARDENED DataLoader config:")
    logger.info(f"  Batch size: {optimized_config['batch_size']} (min 512 enforced)")
    logger.info(f"  Workers: {optimized_config['num_workers']} (all {cpu_count} cores)")
    logger.info(f"  Prefetch factor: {optimized_config['prefetch_factor']}")
    logger.info(f"  Persistent workers: {optimized_config['persistent_workers']}")
    
    return optimized_config


class DeepfakeAudioDataset(Dataset):
    """
    PyTorch Dataset for audio deepfake detection.
    
    Features:
    - Efficient audio loading and feature extraction
    - Automatic class balancing through sampling
    - Optional data augmentation
    - Feature caching for performance
    """
    
    def __init__(self, file_paths: List[str], labels: List[str], 
                 config: Dict[str, Any], augment: bool = False,
                 cache_features: bool = True):
        """
        Initialize deepfake audio dataset.
        
        Args:
            file_paths: List of audio file paths
            labels: List of string labels ("REAL" or "FAKE")
            config: Configuration dictionary
            augment: Whether to apply data augmentation
            cache_features: Whether to cache extracted features
        """
        self.file_paths = file_paths
        self.config = config
        self.augment = augment
        self.cache_features = cache_features
        
        # Setup label encoding
        self.label_encoder = LabelEncoder()
        self.encoded_labels = self.label_encoder.fit_transform(labels)
        self.class_names = self.label_encoder.classes_
        
        # Initialize feature extractor
        self.feature_extractor = AudioFeatureExtractor(config.get('features', {}))
        
        # Setup augmentation if requested
        if augment:
            self.augmentation = AudioAugmentation(config.get('augmentation', {}))
        else:
            self.augmentation = None
            
        # Feature cache with persistent storage
        if cache_features:
            # Create cache directory if it doesn't exist
            cache_dir = Path("output") / "feature_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            
            # OPTIMIZED: Use torch serialization for 3-5x faster cache loading
            if len(file_paths) > 20000:
                cache_name = "features_train.pt"  # Training set - torch format
            elif len(file_paths) > 5000:
                cache_name = "features_val.pt"    # Validation set - torch format
            else:
                cache_name = "features_test.pt"   # Test set - torch format
            self.cache_path = cache_dir / cache_name
            
            # Try to load existing cache (check both .pt and .pkl formats)
            pkl_cache_path = self.cache_path.with_suffix('.pkl')
            pt_cache_path = self.cache_path.with_suffix('.pt')
            
            cache_loaded = False
            
            # Prefer .pt format for faster loading
            if pt_cache_path.exists():
                logger.info(f"Loading optimized feature cache from {pt_cache_path}")
                self.load_cache(str(pt_cache_path))
                if self.feature_cache is not None and len(self.feature_cache) == len(file_paths):
                    logger.info(f"✅ Optimized cache loaded successfully: {len(self.feature_cache)} samples")
                    cache_loaded = True
            
            # Fallback to .pkl format and migrate to .pt
            elif pkl_cache_path.exists():
                logger.info(f"Found legacy cache {pkl_cache_path}, migrating to optimized format...")
                self.load_cache(str(pkl_cache_path))
                if self.feature_cache is not None and len(self.feature_cache) == len(file_paths):
                    logger.info(f"✅ Legacy cache loaded: {len(self.feature_cache)} samples")
                    # Save in optimized format
                    self.save_cache(str(pt_cache_path))
                    logger.info(f"🚀 Cache migrated to optimized format: {pt_cache_path}")
                    # Update cache path to use .pt format
                    self.cache_path = pt_cache_path
                    cache_loaded = True
            
            if not cache_loaded:
                logger.info("No existing cache found, building new optimized cache...")
                self.feature_cache = {}
                self._preload_features()
                self.save_cache(str(pt_cache_path))
                self.cache_path = pt_cache_path
        else:
            self.feature_cache = None
            self.cache_path = None
            
        # Class distribution info
        self.class_counts = Counter(labels)
        
        logger.info(f"Dataset initialized:")
        logger.info(f"  Total samples: {len(file_paths)}")
        logger.info(f"  Classes: {dict(self.class_counts)}")
        logger.info(f"  Feature dimensions: {self.feature_extractor.expected_features}")
        logger.info(f"  Augmentation: {augment}")
        logger.info(f"  Caching: {cache_features}")
    
    def _preload_features(self):
        """Preload and cache features for all samples with optimized processing"""
        import time
        start_time = time.time()
        total_files = len(self.file_paths)
        
        logger.info(f"🎵 Extracting features for {total_files:,} audio files...")
        logger.info("⏱️  This is a one-time process - subsequent runs will use cached features")
        
        failed_extractions = 0
        
        for i, file_path in enumerate(self.file_paths):
            # Progress reporting every 50 files
            if i % 50 == 0 and i > 0:
                elapsed = time.time() - start_time
                rate = i / elapsed
                eta = (total_files - i) / rate if rate > 0 else 0
                logger.info(f"📊 Progress: {i:,}/{total_files:,} ({i/total_files*100:.1f}%) | "
                          f"Rate: {rate:.1f} files/sec | ETA: {eta/60:.1f}m")
                
            try:
                # Load audio file with error handling
                import librosa
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    audio, sr = librosa.load(
                        file_path, 
                        sr=self.config.get('features', {}).get('sample_rate', 16000),
                        duration=30.0  # Limit to 30 seconds max to speed up
                    )
                
                # Extract features
                features = self.feature_extractor.extract_cnn_features(audio, sr)
                self.feature_cache[i] = torch.tensor(features, dtype=torch.float32, device='cpu')
                
            except Exception as e:
                failed_extractions += 1
                if failed_extractions <= 5:  # Only log first few failures
                    logger.warning(f"Failed to extract features for {Path(file_path).name}: {e}")
                elif failed_extractions == 6:
                    logger.warning(f"... and {failed_extractions-5} more failures (suppressing further warnings)")
                    
                # Use zero features as fallback (16x16 = 256 features for CNN)
                self.feature_cache[i] = torch.zeros(16, 16, dtype=torch.float32, device='cpu')
        
        elapsed = time.time() - start_time
        logger.info(f"✅ Feature extraction complete!")
        logger.info(f"   📊 Processed: {len(self.feature_cache):,} samples")
        logger.info(f"   ⏱️  Time taken: {elapsed/60:.1f} minutes")
        logger.info(f"   ⚡ Rate: {len(self.file_paths)/elapsed:.1f} files/second")
        if failed_extractions > 0:
            logger.info(f"   ⚠️  Failed extractions: {failed_extractions} ({failed_extractions/total_files*100:.1f}%)")
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.file_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (features, label)
        """
        # Load features (from cache or extract on-demand)
        if self.feature_cache is not None:
            features = self.feature_cache[idx]
        else:
            # Use existing feature extractor to avoid repeated initialization
            try:
                import librosa
                audio, sr = librosa.load(self.file_paths[idx], sr=self.config.get('features', {}).get('sample_rate', 16000))
                features = self.feature_extractor.extract_cnn_features(audio, sr)
                features = torch.tensor(features, dtype=torch.float32, device='cpu')
            except Exception as e:
                logger.warning(f"Failed to load features for index {idx}: {e}")
                # Use zero features as fallback (16x16 = 256 features)
                features = torch.zeros(16, 16, dtype=torch.float32, device='cpu')
        
        # Apply augmentation if enabled
        if self.augment and self.augmentation is not None:
            # Note: Augmentation is applied to raw audio, not extracted features
            # For feature-level augmentation, we'd need different approach
            pass
        
        # Get label
        label = torch.tensor(self.encoded_labels[idx], dtype=torch.long, device='cpu')
        
        return features, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Calculate class weights for balanced training"""
        class_counts = np.bincount(self.encoded_labels)
        total_samples = len(self.encoded_labels)
        
        # Inverse frequency weighting
        weights = total_samples / (len(class_counts) * class_counts)
        
        return torch.tensor(weights, dtype=torch.float32, device='cpu')
    
    def save_cache(self, cache_path: str):
        """Save feature cache to disk using optimized torch serialization"""
        if self.feature_cache is not None:
            try:
                # Convert to torch format for faster loading
                if cache_path.endswith('.pt'):
                    torch.save(self.feature_cache, cache_path, _use_new_zipfile_serialization=False)
                else:
                    # Fallback to pickle for backward compatibility
                    with open(cache_path, 'wb') as f:
                        pickle.dump(self.feature_cache, f)
                logger.info(f"⚡ Feature cache saved to {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
    
    def load_cache(self, cache_path: str):
        """Load feature cache from disk using optimized torch deserialization"""
        import time
        start_time = time.time()
        
        try:
            # Use torch.load for .pt files (3-5x faster than pickle)
            if cache_path.endswith('.pt'):
                cache_data = torch.load(cache_path, map_location='cpu')
            else:
                # Fallback to pickle for .pkl files
                with open(cache_path, 'rb') as f:
                    cache_data = pickle.load(f)
            
            # Ensure all cached tensors are on CPU
            if isinstance(cache_data, dict):
                self.feature_cache = {}
                for k, v in cache_data.items():
                    if isinstance(v, torch.Tensor):
                        self.feature_cache[k] = v.cpu()
                    else:
                        self.feature_cache[k] = v
            else:
                self.feature_cache = cache_data
            
            load_time = time.time() - start_time
            logger.info(f"⚡ Feature cache loaded from {cache_path} in {load_time:.2f}s")
            
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            self.feature_cache = None


def get_file_paths_and_labels(data_dir: str) -> Tuple[List[str], List[str]]:
    """
    Scan directory structure to get file paths and labels.
    
    Expected structure:
    data_dir/
    ├── REAL/
    │   ├── audio1.wav
    │   └── audio2.wav
    └── FAKE/
        ├── audio3.wav
        └── audio4.wav
    
    Args:
        data_dir: Root directory containing REAL and FAKE subdirectories
        
    Returns:
        Tuple of (file_paths, labels)
    """
    data_path = Path(data_dir)
    file_paths = []
    labels = []
    
    # Supported audio formats
    audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg'}
    
    # Check for different directory naming conventions
    possible_class_dirs = [
        ['REAL', 'FAKE'],      # Original format
        ['real', 'fake'],      # New format lowercase
        ['train', 'val', 'test']  # Split-based format
    ]
    
    # Detect which format is being used
    class_dirs = None
    for possible_dirs in possible_class_dirs:
        if all((data_path / d).exists() for d in possible_dirs):
            class_dirs = possible_dirs
            break
    
    if class_dirs is None:
        # Check if it's a split-based dataset
        if (data_path / 'train').exists():
            return get_split_based_files(data_dir)
        else:
            raise ValueError(f"No recognized class directories found in {data_dir}")
    
    for class_dir in class_dirs:
        if class_dir in ['train', 'val', 'test']:
            continue  # Skip split directories in this function
            
        class_path = data_path / class_dir
        
        if not class_path.exists():
            logger.warning(f"Class directory not found: {class_path}")
            continue
            
        # Get all audio files in class directory
        class_files = []
        for ext in audio_extensions:
            class_files.extend(class_path.glob(f'**/*{ext}'))
        
        for file_path in class_files:
            file_paths.append(str(file_path))
            labels.append(class_dir)
    
    logger.info(f"Found {len(file_paths)} audio files:")
    label_counts = Counter(labels)
    for label, count in label_counts.items():
        logger.info(f"  {label}: {count} files")
    
    return file_paths, labels


def get_split_based_files(data_dir: str, split: str = 'train') -> Tuple[List[str], List[str]]:
    """
    Get file paths and labels from split-based dataset structure.
    
    Expected structure:
    data_dir/
    ├── train/
    │   ├── fake/
    │   └── real/
    ├── val/
    │   ├── fake/
    │   └── real/
    └── test/
        ├── fake/
        └── real/
    
    Args:
        data_dir: Root directory containing train/val/test splits
        split: Which split to load ('train', 'val', or 'test')
        
    Returns:
        Tuple of (file_paths, labels)
    """
    data_path = Path(data_dir) / split
    file_paths = []
    labels = []
    
    # Supported audio formats
    audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg'}
    
    # Check for class directories (both lowercase and uppercase)
    class_mappings = {'fake': 'FAKE', 'real': 'REAL'}
    
    for class_dir_name in ['fake', 'real']:
        class_path = data_path / class_dir_name
        
        if not class_path.exists():
            logger.warning(f"Class directory not found: {class_path}")
            continue
            
        # Get all audio files in class directory
        class_files = []
        for ext in audio_extensions:
            class_files.extend(class_path.glob(f'**/*{ext}'))
        
        for file_path in class_files:
            file_paths.append(str(file_path))
            labels.append(class_mappings[class_dir_name])  # Convert to standard format
    
    logger.info(f"Found {len(file_paths)} audio files in {split} split:")
    label_counts = Counter(labels)
    for label, count in label_counts.items():
        logger.info(f"  {label}: {count} files")
    
    return file_paths, labels


def create_split_based_loaders(config: Dict[str, Any]) -> Dict[str, DataLoader]:
    """
    Create data loaders from pre-split dataset structure.
    
    Args:
        config: Configuration dictionary containing data settings
        
    Returns:
        Dictionary containing 'train', 'val', and 'test' DataLoaders
    """
    data_dir = config.get('data_dir', 'data')
    
    # Load each split
    train_paths, train_labels = get_split_based_files(data_dir, 'train')
    val_paths, val_labels = get_split_based_files(data_dir, 'val')
    
    # Check if test split exists
    test_paths, test_labels = [], []
    test_split_path = Path(data_dir) / 'test'
    if test_split_path.exists():
        test_paths, test_labels = get_split_based_files(data_dir, 'test')
    
    # Create datasets
    train_dataset = DeepfakeAudioDataset(
        train_paths, train_labels, config,
        augment=config.get('use_augmentation', False),
        cache_features=config.get('cache_features', True)
    )
    
    val_dataset = DeepfakeAudioDataset(
        val_paths, val_labels, config,
        augment=False,  # No augmentation for validation
        cache_features=config.get('cache_features', True)
    )
    
    # Get optimized DataLoader configuration for M1 Pro
    dl_config = _get_optimized_dataloader_config(config)
    batch_size = dl_config['batch_size']
    num_workers = dl_config['num_workers']
    pin_memory = dl_config['pin_memory']
    persistent_workers = dl_config['persistent_workers']
    prefetch_factor = dl_config['prefetch_factor']
    drop_last_train = dl_config['drop_last_train']
    drop_last_val = dl_config['drop_last_val']
    
    # Balanced sampling for training
    train_sampler = create_balanced_sampler(
        train_dataset.encoded_labels, 
        sample_multiplier=config.get('sample_multiplier', 1.0)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=drop_last_train
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=drop_last_val
    )
    
    data_loaders = {
        'train': train_loader,
        'val': val_loader
    }
    
    # Add test loader if available
    if test_paths:
        test_dataset = DeepfakeAudioDataset(
            test_paths, test_labels, config,
            augment=False, cache_features=config.get('cache_features', True)
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            drop_last=drop_last_val
        )
        
        data_loaders['test'] = test_loader
    
    # Log dataset information
    logger.info("Split-based data loaders created:")
    logger.info(f"  Training samples: {len(train_dataset)}")
    logger.info(f"  Validation samples: {len(val_dataset)}")
    if test_paths:
        logger.info(f"  Test samples: {len(test_dataset)}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Number of workers: {num_workers}")
    
    return data_loaders


def create_balanced_sampler(labels: List[int], sample_multiplier: float = 1.0) -> WeightedRandomSampler:
    """
    Create weighted random sampler for balanced training.
    
    Args:
        labels: Encoded integer labels
        sample_multiplier: Multiplier for total samples per epoch
        
    Returns:
        WeightedRandomSampler for balanced sampling
    """
    class_counts = np.bincount(labels)
    total_samples = len(labels)
    
    # Calculate weights (inverse frequency)
    weights = 1.0 / class_counts
    sample_weights = [weights[label] for label in labels]
    
    # Number of samples to draw per epoch
    num_samples = int(total_samples * sample_multiplier)
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=True
    )
    
    return sampler


def create_data_loaders(config: Dict[str, Any], val_split: float = 0.2, 
                       test_split: float = 0.0) -> Dict[str, DataLoader]:
    """
    Create train/validation/test data loaders from configuration.
    
    Args:
        config: Configuration dictionary containing data settings
        val_split: Fraction of data to use for validation
        test_split: Fraction of data to use for testing
        
    Returns:
        Dictionary containing 'train', 'val', and optionally 'test' DataLoaders
    """
    # Get data directory and check if it's a split-based dataset
    data_dir = config.get('data_dir', 'data/AUDIO')
    data_path = Path(data_dir)
    
    # Check if this is a split-based dataset
    if (data_path / 'train').exists() and (data_path / 'val').exists():
        logger.info("Detected split-based dataset structure")
        return create_split_based_loaders(config)
    
    # Original single-directory approach
    file_paths, labels = get_file_paths_and_labels(data_dir)
    
    if len(file_paths) == 0:
        raise ValueError(f"No audio files found in {data_dir}")
    
    # Split data
    if test_split > 0:
        # Three-way split: train/val/test
        train_paths, test_paths, train_labels, test_labels = train_test_split(
            file_paths, labels, test_size=test_split, 
            stratify=labels, random_state=42
        )
        
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_paths, train_labels, 
            test_size=val_split / (1 - test_split),
            stratify=train_labels, random_state=42
        )
    else:
        # Two-way split: train/val
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            file_paths, labels, test_size=val_split,
            stratify=labels, random_state=42
        )
        test_paths, test_labels = [], []
    
    # Create datasets
    train_dataset = DeepfakeAudioDataset(
        train_paths, train_labels, config,
        augment=config.get('use_augmentation', False),
        cache_features=config.get('cache_features', True)
    )
    
    val_dataset = DeepfakeAudioDataset(
        val_paths, val_labels, config,
        augment=False,  # No augmentation for validation
        cache_features=config.get('cache_features', True)
    )
    
    # Get optimized DataLoader configuration for M1 Pro
    dl_config = _get_optimized_dataloader_config(config)
    batch_size = dl_config['batch_size']
    num_workers = dl_config['num_workers']
    pin_memory = dl_config['pin_memory']
    persistent_workers = dl_config['persistent_workers']
    prefetch_factor = dl_config['prefetch_factor']
    drop_last_train = dl_config['drop_last_train']
    drop_last_val = dl_config['drop_last_val']
    
    # Balanced sampling for training
    train_sampler = create_balanced_sampler(
        train_dataset.encoded_labels, 
        sample_multiplier=config.get('sample_multiplier', 1.0)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=drop_last_train
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        drop_last=drop_last_val
    )
    
    data_loaders = {
        'train': train_loader,
        'val': val_loader
    }
    
    # Add test loader if needed
    if test_split > 0:
        test_dataset = DeepfakeAudioDataset(
            test_paths, test_labels, config,
            augment=False, cache_features=config.get('cache_features', True)
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            drop_last=drop_last_val
        )
        
        data_loaders['test'] = test_loader
    
    # Log dataset information
    logger.info("Data loaders created:")
    logger.info(f"  Training samples: {len(train_dataset)}")
    logger.info(f"  Validation samples: {len(val_dataset)}")
    if test_split > 0:
        logger.info(f"  Test samples: {len(test_dataset)}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Number of workers: {num_workers}")
    
    return data_loaders


def analyze_dataset_balance(labels: List[str]) -> Dict[str, Any]:
    """
    Analyze class balance in dataset.
    
    Args:
        labels: List of string labels
        
    Returns:
        Dictionary with balance statistics
    """
    label_counts = Counter(labels)
    total_samples = len(labels)
    
    balance_stats = {
        'total_samples': total_samples,
        'class_counts': dict(label_counts),
        'class_percentages': {
            label: count / total_samples * 100 
            for label, count in label_counts.items()
        }
    }
    
    # Calculate imbalance ratio
    if len(label_counts) == 2:
        counts = list(label_counts.values())
        imbalance_ratio = max(counts) / min(counts)
        balance_stats['imbalance_ratio'] = imbalance_ratio
        balance_stats['is_balanced'] = imbalance_ratio < 2.0  # Consider balanced if ratio < 2
    
    return balance_stats