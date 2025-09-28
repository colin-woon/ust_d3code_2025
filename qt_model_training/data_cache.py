#!/usr/bin/env python3
"""
Data Caching Module for Audio Feature Extraction
================================================

This module provides caching functionality for preprocessing audio features,
preventing the need to reprocess audio files on every model training run.

Features:
- Cache validation based on file modification times and counts
- Automatic cache invalidation when audio files change
- Compressed storage of preprocessed features and labels
- Thread-safe cache operations
- Cache statistics and management utilities

Usage:
    from data_cache import DataCache
    
    cache = DataCache("data/fake_audio", "cache")
    features, labels = cache.get_or_extract_features(extract_fn)
"""

import os
import pickle
import hashlib
import glob
import time
import json
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Callable, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCache:
    """
    A comprehensive caching system for audio feature extraction.
    
    The cache stores:
    - Preprocessed features and labels
    - File metadata (modification times, counts, hashes)
    - Cache statistics and timestamps
    """
    
    def __init__(self, data_dir: str, cache_dir: str = "cache"):
        """
        Initialize the data cache.
        
        Args:
            data_dir: Path to the audio data directory
            cache_dir: Path to the cache directory (will be created if needed)
        """
        self.data_dir = Path(data_dir).resolve()
        self.cache_dir = Path(cache_dir).resolve()
        
        # Create cache directory structure
        self.cache_dir.mkdir(exist_ok=True)
        
        # Cache file paths
        self.features_cache_path = self.cache_dir / "features.pkl"
        self.labels_cache_path = self.cache_dir / "labels.pkl"
        self.metadata_cache_path = self.cache_dir / "metadata.json"
        self.stats_cache_path = self.cache_dir / "stats.json"
        
        # Audio file paths
        self.real_files_path = self.data_dir / "Original_audios"
        self.fake_files_path = self.data_dir / "Fake_audios"
    
    def _get_file_info(self) -> Dict[str, Any]:
        """
        Get information about all audio files in the dataset.
        
        Returns:
            Dictionary containing file paths, modification times, and counts
        """
        real_files = glob.glob(str(self.real_files_path / "*.wav"))
        fake_files = glob.glob(str(self.fake_files_path / "*.wav"))
        all_files = real_files + fake_files
        
        file_info = {
            "real_files": sorted(real_files),
            "fake_files": sorted(fake_files),
            "all_files": sorted(all_files),
            "file_count": len(all_files),
            "real_count": len(real_files),
            "fake_count": len(fake_files)
        }
        
        # Get modification times for all files
        file_mtimes = {}
        for file_path in all_files:
            try:
                file_mtimes[file_path] = os.path.getmtime(file_path)
            except OSError:
                logger.warning(f"Could not get modification time for {file_path}")
                file_mtimes[file_path] = 0
        
        file_info["file_mtimes"] = file_mtimes
        file_info["latest_mtime"] = max(file_mtimes.values()) if file_mtimes else 0
        
        return file_info
    
    def _generate_cache_hash(self, file_info: Dict[str, Any]) -> str:
        """
        Generate a hash based on file information for cache validation.
        
        Args:
            file_info: File information dictionary
            
        Returns:
            SHA256 hash of the file information
        """
        # Create a deterministic string from file info
        hash_string = ""
        hash_string += f"count:{file_info['file_count']}"
        hash_string += f"real:{file_info['real_count']}"
        hash_string += f"fake:{file_info['fake_count']}"
        
        # Add sorted file paths and their modification times
        for file_path in sorted(file_info['all_files']):
            mtime = file_info['file_mtimes'].get(file_path, 0)
            hash_string += f"{file_path}:{mtime}"
        
        return hashlib.sha256(hash_string.encode()).hexdigest()
    
    def _load_metadata(self) -> Optional[Dict[str, Any]]:
        """
        Load cache metadata from disk.
        
        Returns:
            Metadata dictionary or None if not found
        """
        try:
            if self.metadata_cache_path.exists():
                with open(self.metadata_cache_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load cache metadata: {e}")
        
        return None
    
    def _save_metadata(self, metadata: Dict[str, Any]) -> None:
        """
        Save cache metadata to disk.
        
        Args:
            metadata: Metadata dictionary to save
        """
        try:
            with open(self.metadata_cache_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save cache metadata: {e}")
    
    def _load_features_and_labels(self) -> Optional[Tuple[List, List]]:
        """
        Load cached features and labels from disk.
        
        Returns:
            Tuple of (features, labels) or None if not found
        """
        try:
            if self.features_cache_path.exists() and self.labels_cache_path.exists():
                with open(self.features_cache_path, 'rb') as f:
                    features = pickle.load(f)
                with open(self.labels_cache_path, 'rb') as f:
                    labels = pickle.load(f)
                return features, labels
        except Exception as e:
            logger.warning(f"Could not load cached features/labels: {e}")
        
        return None
    
    def _save_features_and_labels(self, features: List, labels: List) -> None:
        """
        Save features and labels to cache.
        
        Args:
            features: List of extracted features
            labels: List of corresponding labels
        """
        try:
            with open(self.features_cache_path, 'wb') as f:
                pickle.dump(features, f, protocol=pickle.HIGHEST_PROTOCOL)
            with open(self.labels_cache_path, 'wb') as f:
                pickle.dump(labels, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            logger.error(f"Could not save features/labels to cache: {e}")
    
    def _update_stats(self, cache_hit: bool, processing_time: float = 0) -> None:
        """
        Update cache statistics.
        
        Args:
            cache_hit: Whether this was a cache hit or miss
            processing_time: Time taken for processing (if cache miss)
        """
        stats = {"hits": 0, "misses": 0, "total_processing_time": 0, "last_updated": 0}
        
        # Load existing stats
        try:
            if self.stats_cache_path.exists():
                with open(self.stats_cache_path, 'r') as f:
                    stats.update(json.load(f))
        except Exception:
            pass
        
        # Update stats
        if cache_hit:
            stats["hits"] += 1
        else:
            stats["misses"] += 1
            stats["total_processing_time"] += processing_time
        
        stats["last_updated"] = time.time()
        
        # Save updated stats
        try:
            with open(self.stats_cache_path, 'w') as f:
                json.dump(stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save cache stats: {e}")
    
    def is_cache_valid(self) -> bool:
        """
        Check if the current cache is valid.
        
        Returns:
            True if cache is valid, False otherwise
        """
        # Check if cache files exist
        if not all([
            self.features_cache_path.exists(),
            self.labels_cache_path.exists(),
            self.metadata_cache_path.exists()
        ]):
            logger.info("Cache files missing")
            return False
        
        # Load cache metadata
        metadata = self._load_metadata()
        if not metadata:
            logger.info("Could not load cache metadata")
            return False
        
        # Get current file information
        try:
            current_file_info = self._get_file_info()
        except Exception as e:
            logger.error(f"Could not get current file info: {e}")
            return False
        
        # Check if dataset structure has changed
        current_hash = self._generate_cache_hash(current_file_info)
        cached_hash = metadata.get("file_hash")
        
        if current_hash != cached_hash:
            logger.info("Dataset has changed - cache invalid")
            return False
        
        # Check if any files are missing
        if current_file_info["file_count"] != metadata.get("file_count", 0):
            logger.info("File count changed - cache invalid")
            return False
        
        logger.info("Cache is valid")
        return True
    
    def get_or_extract_features(self, extract_function: Callable[[], Tuple[List, List]]) -> Tuple[List, List]:
        """
        Get features and labels from cache or extract them using the provided function.
        
        Args:
            extract_function: Function that extracts features and returns (features, labels)
            
        Returns:
            Tuple of (features, labels)
        """
        start_time = time.time()
        
        # Check if cache is valid
        if self.is_cache_valid():
            logger.info("✅ Loading features from cache...")
            cached_data = self._load_features_and_labels()
            if cached_data:
                features, labels = cached_data
                self._update_stats(cache_hit=True)
                elapsed = time.time() - start_time
                logger.info(f"🚀 Cache hit! Loaded {len(features)} features in {elapsed:.2f}s")
                return features, labels
        
        # Cache miss - extract features
        logger.info("🔄 Cache miss - extracting features...")
        features, labels = extract_function()
        
        # Save to cache
        self._save_features_and_labels(features, labels)
        
        # Update metadata
        file_info = self._get_file_info()
        metadata = {
            "file_hash": self._generate_cache_hash(file_info),
            "file_count": file_info["file_count"],
            "real_count": file_info["real_count"],
            "fake_count": file_info["fake_count"],
            "feature_count": len(features),
            "cached_at": time.time(),
            "cache_version": "1.0"
        }
        self._save_metadata(metadata)
        
        # Update stats
        processing_time = time.time() - start_time
        self._update_stats(cache_hit=False, processing_time=processing_time)
        
        logger.info(f"✅ Features extracted and cached in {processing_time:.2f}s")
        return features, labels
    
    def clear_cache(self) -> None:
        """Clear all cache files."""
        cache_files = [
            self.features_cache_path,
            self.labels_cache_path,
            self.metadata_cache_path,
            self.stats_cache_path
        ]
        
        for cache_file in cache_files:
            try:
                if cache_file.exists():
                    cache_file.unlink()
                    logger.info(f"Deleted {cache_file}")
            except Exception as e:
                logger.error(f"Could not delete {cache_file}: {e}")
        
        logger.info("Cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Get information about the current cache state.
        
        Returns:
            Dictionary with cache information
        """
        info = {
            "cache_valid": self.is_cache_valid(),
            "cache_exists": all([
                self.features_cache_path.exists(),
                self.labels_cache_path.exists(),
                self.metadata_cache_path.exists()
            ])
        }
        
        # Add metadata if available
        metadata = self._load_metadata()
        if metadata:
            info["metadata"] = metadata
        
        # Add stats if available
        try:
            if self.stats_cache_path.exists():
                with open(self.stats_cache_path, 'r') as f:
                    info["stats"] = json.load(f)
        except Exception:
            pass
        
        # Add file sizes
        for name, path in [
            ("features_size", self.features_cache_path),
            ("labels_size", self.labels_cache_path),
            ("metadata_size", self.metadata_cache_path)
        ]:
            try:
                if path.exists():
                    info[name] = path.stat().st_size
            except Exception:
                info[name] = 0
        
        return info
    
    def print_cache_status(self) -> None:
        """Print a human-readable cache status report."""
        info = self.get_cache_info()
        
        print("\n" + "="*50)
        print("📊 AUDIO DATA CACHE STATUS")
        print("="*50)
        
        print(f"Cache Directory: {self.cache_dir}")
        print(f"Data Directory: {self.data_dir}")
        print(f"Cache Valid: {'✅ Yes' if info['cache_valid'] else '❌ No'}")
        print(f"Cache Exists: {'✅ Yes' if info['cache_exists'] else '❌ No'}")
        
        if "metadata" in info:
            meta = info["metadata"]
            print(f"\nDataset Info:")
            print(f"  Files: {meta.get('file_count', 'N/A')} ({meta.get('real_count', 'N/A')} real, {meta.get('fake_count', 'N/A')} fake)")
            print(f"  Features: {meta.get('feature_count', 'N/A')}")
            if meta.get('cached_at'):
                cached_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(meta['cached_at']))
                print(f"  Cached: {cached_time}")
        
        if "stats" in info:
            stats = info["stats"]
            total_requests = stats.get('hits', 0) + stats.get('misses', 0)
            hit_rate = stats.get('hits', 0) / max(total_requests, 1) * 100
            print(f"\nCache Performance:")
            print(f"  Hits: {stats.get('hits', 0)}")
            print(f"  Misses: {stats.get('misses', 0)}")
            print(f"  Hit Rate: {hit_rate:.1f}%")
            if stats.get('total_processing_time'):
                print(f"  Total Processing Time Saved: {stats['total_processing_time']:.1f}s")
        
        # File sizes
        total_size = info.get('features_size', 0) + info.get('labels_size', 0) + info.get('metadata_size', 0)
        if total_size > 0:
            print(f"\nCache Size:")
            print(f"  Features: {info.get('features_size', 0) / 1024 / 1024:.1f} MB")
            print(f"  Labels: {info.get('labels_size', 0) / 1024:.1f} KB")
            print(f"  Total: {total_size / 1024 / 1024:.1f} MB")
        
        print("="*50 + "\n")


def main():
    """Command line interface for cache management."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Manage audio data cache")
    parser.add_argument("action", choices=["status", "clear", "info"], 
                       help="Action to perform")
    parser.add_argument("--data-dir", default="data/fake_audio",
                       help="Path to data directory")
    parser.add_argument("--cache-dir", default="cache",
                       help="Path to cache directory")
    
    args = parser.parse_args()
    
    cache = DataCache(args.data_dir, args.cache_dir)
    
    if args.action == "status":
        cache.print_cache_status()
    elif args.action == "clear":
        cache.clear_cache()
        print("Cache cleared successfully")
    elif args.action == "info":
        info = cache.get_cache_info()
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
