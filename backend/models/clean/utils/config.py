"""
Configuration Management for QuantumBaes
=======================================

Unified configuration loading, validation, and management system.

Author: QuantumBaes Production Implementation
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional, Union
import json
from dataclasses import dataclass, asdict
import torch

import logging
logger = logging.getLogger(__name__)


@dataclass
class HardwareConfig:
    """Hardware and performance configuration"""
    device: str = "cpu"
    batch_size: int = 16
    num_workers: int = 0
    pin_memory: bool = False
    torch_threads: int = 4
    memory_limit_gb: int = 8


@dataclass  
class ModelConfig:
    """Model architecture configuration"""
    type: str = "quantum_cnn"
    input_features: int = 64
    n_classes: int = 2
    n_qubits: int = 8
    q_depth: int = 6
    target_reduction: float = 0.7


@dataclass
class TrainingConfig:
    """Training hyperparameters and settings"""
    epochs: int = 30
    learning_rate: float = 0.001
    quantum_lr: float = 0.0001
    batch_size: int = 16
    weight_decay: float = 0.0001
    patience: int = 10
    validation_split: float = 0.2


class ConfigManager:
    """
    Central configuration management system.
    
    Handles loading, validation, environment variable substitution,
    and configuration inheritance for the QuantumBaes project.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file (uses default if None)
        """
        self.config_path = config_path or self._find_default_config()
        self.config = {}
        self.environment_overrides = {}
        
        if self.config_path and os.path.exists(self.config_path):
            self.load_config()
        else:
            logger.warning(f"Config file not found: {self.config_path}")
            self.config = self._get_default_config()
    
    def _find_default_config(self) -> str:
        """Find default configuration file in project directory"""
        # Look for config.yaml in current directory and parent directories
        current_dir = Path.cwd()
        
        for path in [current_dir] + list(current_dir.parents):
            config_file = path / "config.yaml"
            if config_file.exists():
                return str(config_file)
        
        # Fallback to current directory
        return "config.yaml"
    
    def load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Optional path to config file
            
        Returns:
            Loaded configuration dictionary
        """
        if config_path:
            self.config_path = config_path
            
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            
            # Apply environment variable substitutions
            self._apply_environment_substitutions()
            
            # Validate configuration
            self._validate_config()
            
            logger.info(f"Configuration loaded from {self.config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load config from {self.config_path}: {e}")
            self.config = self._get_default_config()
        
        return self.config
    
    def _apply_environment_substitutions(self):
        """Apply environment variable substitutions in config values"""
        def substitute_env_vars(obj):
            if isinstance(obj, dict):
                return {k: substitute_env_vars(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [substitute_env_vars(item) for item in obj]
            elif isinstance(obj, str):
                # Replace ${VAR} or $VAR with environment variable values
                import re
                def replace_env(match):
                    var_name = match.group(1) or match.group(2)
                    return os.environ.get(var_name, match.group(0))
                
                obj = re.sub(r'\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)', replace_env, obj)
                return obj
            else:
                return obj
        
        self.config = substitute_env_vars(self.config)
    
    def _validate_config(self):
        """Validate configuration values and apply corrections"""
        # Validate device availability
        device = self.config.get('training', {}).get('device', 'cpu')
        if device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.config['training']['device'] = 'cpu'
        elif device == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            logger.warning("MPS requested but not available, falling back to CPU")
            self.config['training']['device'] = 'cpu'
        
        # Validate data directory
        data_dir = self.config.get('data', {}).get('data_dir')
        if data_dir and not os.path.exists(data_dir):
            logger.warning(f"Data directory not found: {data_dir}")
        
        # Validate quantum parameters
        model_type = self.config.get('model', {}).get('type', 'quantum_cnn')
        if model_type == 'quantum_cnn':
            n_qubits = self.config.get('model', {}).get('quantum', {}).get('n_qubits', 8)
            if n_qubits > 12:
                logger.warning(f"Large quantum circuit ({n_qubits} qubits) may be slow")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'model.type' or 'training.learning_rate')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key
            value: Value to set
        """
        keys = key.split('.')
        config_dict = self.config
        
        # Navigate to parent dictionary
        for k in keys[:-1]:
            if k not in config_dict:
                config_dict[k] = {}
            config_dict = config_dict[k]
        
        # Set final value
        config_dict[keys[-1]] = value
    
    def update(self, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of updates to apply
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config, updates)
    
    def save_config(self, output_path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            output_path: Path to save config (uses current path if None)
        """
        output_path = output_path or self.config_path
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save config to {output_path}: {e}")
    
    def create_model_config(self) -> ModelConfig:
        """Create structured model configuration"""
        model_cfg = self.config.get('model', {})
        quantum_cfg = model_cfg.get('quantum', {})
        
        return ModelConfig(
            type=model_cfg.get('type', 'quantum_cnn'),
            input_features=model_cfg.get('input_features', 64),
            n_classes=model_cfg.get('n_classes', 2),
            n_qubits=quantum_cfg.get('n_qubits', 8),
            q_depth=quantum_cfg.get('q_depth', 6),
            target_reduction=quantum_cfg.get('target_reduction', 0.7)
        )
    
    def create_training_config(self) -> TrainingConfig:
        """Create structured training configuration"""
        training_cfg = self.config.get('training', {})
        
        return TrainingConfig(
            epochs=training_cfg.get('epochs', 30),
            learning_rate=training_cfg.get('learning_rate', 0.001),
            quantum_lr=training_cfg.get('quantum_lr', 0.0001),
            batch_size=training_cfg.get('batch_size', 16),
            weight_decay=training_cfg.get('weight_decay', 0.0001),
            patience=training_cfg.get('patience', 10),
            validation_split=training_cfg.get('validation_split', 0.2)
        )
    
    def get_device(self) -> torch.device:
        """Get PyTorch device from configuration"""
        device_str = self.get('training.device', 'cpu')
        
        if device_str == 'cuda' and torch.cuda.is_available():
            device = torch.device('cuda')
        elif device_str == 'mps' and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
            
        return device
    
    def setup_logging(self):
        """Configure logging from configuration settings"""
        log_config = self.config.get('logging', {})
        
        level = getattr(logging, log_config.get('level', 'INFO').upper())
        
        # Get root logger and clear any existing handlers to prevent duplicates
        root_logger = logging.getLogger()
        
        # Clear existing handlers to prevent duplicate output
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Set log level
        root_logger.setLevel(level)
        
        # Console handler
        if log_config.get('console_output', True):
            console_handler = logging.StreamHandler()
            console_handler.setLevel(level)
            formatter = logging.Formatter('%(message)s')  # Simple format for clean output
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        # File handler
        log_file = log_config.get('log_file')
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration when file is not available"""
        return {
            'project': {'name': 'QuantumBaes', 'version': '1.0.0'},
            'model': {
                'type': 'quantum_cnn',
                'input_features': 64,
                'n_classes': 2,
                'quantum': {
                    'n_qubits': 8,
                    'q_depth': 6,
                    'target_reduction': 0.7,
                    'cache_quantum_params': True
                }
            },
            'training': {
                'device': 'cpu',
                'batch_size': 16,
                'epochs': 30,
                'learning_rate': 0.001,
                'quantum_lr': 0.0001,
                'patience': 10,
                'validation_split': 0.2
            },
            'data': {
                'data_dir': 'data/AUDIO',
                'sample_rate': 16000,
                'features': {
                    'n_mfcc': 40,
                    'statistical_features': True
                }
            },
            'loss': {'type': 'focal', 'alpha': 0.75, 'gamma': 2.0},
            'logging': {'level': 'INFO', 'console_output': True}
        }


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to load configuration.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_manager = ConfigManager(config_path)
    return config_manager.config


def create_config_from_args(args) -> Dict[str, Any]:
    """
    Create configuration from command line arguments.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Configuration dictionary with overrides
    """
    config_manager = ConfigManager(getattr(args, 'config', None))
    
    # Apply command line overrides
    overrides = {}
    
    if hasattr(args, 'quantum') and args.quantum is not None:
        overrides['model'] = {'type': 'quantum_cnn' if args.quantum else 'classical_cnn'}
    
    if hasattr(args, 'batch_size') and args.batch_size is not None:
        overrides['training'] = {'batch_size': args.batch_size}
    
    if hasattr(args, 'learning_rate') and args.learning_rate is not None:
        overrides['training'] = overrides.get('training', {})
        overrides['training']['learning_rate'] = args.learning_rate
    
    if hasattr(args, 'device') and args.device is not None:
        overrides['training'] = overrides.get('training', {})
        overrides['training']['device'] = args.device
    
    if overrides:
        config_manager.update(overrides)
    
    return config_manager.config


# Global configuration manager instance
_global_config_manager = None


def get_global_config() -> ConfigManager:
    """Get global configuration manager instance"""
    global _global_config_manager
    if _global_config_manager is None:
        _global_config_manager = ConfigManager()
    return _global_config_manager


def init_global_config(config_path: Optional[str] = None):
    """Initialize global configuration manager"""
    global _global_config_manager
    _global_config_manager = ConfigManager(config_path)