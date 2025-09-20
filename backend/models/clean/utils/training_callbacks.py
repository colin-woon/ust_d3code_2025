#!/usr/bin/env python3
"""
Training Callbacks for QuantumBaes
==================================

Extensible callback system for training progress tracking and monitoring.
"""

import time
import logging
from typing import Dict, Any, List, Optional
from abc import ABC, abstractmethod
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


class TrainingCallback(ABC):
    """Base class for training callbacks"""
    
    @abstractmethod
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        """Called at the start of training"""
        pass
    
    @abstractmethod
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        """Called at the start of each epoch"""
        pass
    
    @abstractmethod
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        """Called at the end of each batch"""
        pass
    
    @abstractmethod
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        """Called at the end of each epoch"""
        pass
    
    @abstractmethod
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        """Called at the end of training"""
        pass


class ProgressLoggerCallback(TrainingCallback):
    """Advanced progress logging callback with detailed metrics"""
    
    def __init__(self, log_frequency: int = 10):
        self.log_frequency = log_frequency
        self.start_time = None
        self.epoch_start_time = None
        self.batch_times = []
        
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        self.start_time = time.time()
        logger.info("🚀 Advanced progress tracking enabled")
        
        # Log model info if available
        if hasattr(model, 'get_parameter_count'):
            param_count = model.get_parameter_count()
            logger.info(f"📊 Model parameters: {param_count}")
    
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        self.epoch_start_time = time.time()
        self.batch_times = []
        
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        # Record batch timing
        if self.epoch_start_time:
            batch_time = time.time() - self.epoch_start_time
            self.batch_times.append(batch_time)
            
        # Log detailed progress at specified frequency
        if batch_idx % self.log_frequency == 0:
            logger.debug(f"Batch {batch_idx}: {batch_metrics}")
    
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
        
        # Calculate batch timing statistics
        if self.batch_times:
            avg_batch_time = sum(self.batch_times) / len(self.batch_times)
            logger.info(f"⏱️  Epoch {epoch} timing: {epoch_time:.2f}s total, "
                       f"{avg_batch_time:.3f}s avg/batch")
    
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        total_time = time.time() - self.start_time if self.start_time else 0
        logger.info(f"🎉 Training completed in {total_time:.2f}s")


class ModelCheckpointCallback(TrainingCallback):
    """Save model checkpoints during training"""
    
    def __init__(self, save_dir: str, save_frequency: int = 5, save_best_only: bool = True):
        self.save_dir = Path(save_dir)
        self.save_frequency = save_frequency
        self.save_best_only = save_best_only
        self.best_metric = 0.0
        self.save_dir.mkdir(exist_ok=True, parents=True)
        
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        self.model = model
        logger.info(f"💾 Model checkpointing enabled: {self.save_dir}")
    
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        pass
    
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        pass
    
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        val_acc = epoch_metrics.get('val_accuracy', 0.0)
        
        should_save = False
        if self.save_best_only:
            if val_acc > self.best_metric:
                self.best_metric = val_acc
                should_save = True
        else:
            should_save = (epoch % self.save_frequency == 0)
            
        if should_save:
            checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(self.model.state_dict(), checkpoint_path)
            logger.info(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        final_path = self.save_dir / "final_model.pt"
        torch.save(self.model.state_dict(), final_path)
        logger.info(f"💾 Final model saved: {final_path}")


class MetricsTrackerCallback(TrainingCallback):
    """Track and export training metrics"""
    
    def __init__(self, export_path: Optional[str] = None):
        self.metrics_history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'epoch_times': []
        }
        self.export_path = Path(export_path) if export_path else None
        
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        logger.info("📈 Metrics tracking enabled")
        
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        self.epoch_start = time.time()
        
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        pass
    
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        # Store metrics
        epoch_time = time.time() - self.epoch_start
        
        self.metrics_history['train_loss'].append(epoch_metrics.get('train_loss', 0.0))
        self.metrics_history['train_accuracy'].append(epoch_metrics.get('train_accuracy', 0.0))
        self.metrics_history['val_loss'].append(epoch_metrics.get('val_loss', 0.0))
        self.metrics_history['val_accuracy'].append(epoch_metrics.get('val_accuracy', 0.0))
        self.metrics_history['epoch_times'].append(epoch_time)
        
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        if self.export_path:
            import json
            with open(self.export_path, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)
            logger.info(f"📊 Metrics exported to: {self.export_path}")


class PlotGeneratorCallback(TrainingCallback):
    """Generate matplotlib plots automatically during training"""
    
    def __init__(self, output_dir: str, plot_frequency: int = 5, save_all_epochs: bool = False):
        self.output_dir = Path(output_dir)
        self.plot_frequency = plot_frequency
        self.save_all_epochs = save_all_epochs
        self.metrics_history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'epoch_times': [],
            'learning_rates': [],
            'memory_usage': []
        }
        
        # Create plots directory
        self.plots_dir = self.output_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True, parents=True)
        
        # Configure matplotlib for better plots
        mplstyle.use('default')
        plt.rcParams.update({
            'figure.figsize': (12, 8),
            'font.size': 11,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'lines.linewidth': 2,
            'axes.linewidth': 1.2,
            'xtick.major.size': 6,
            'ytick.major.size': 6
        })
        
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        self.config = config
        self.model_type = config.get('model', {}).get('type', 'unknown')
        logger.info(f"📊 Plot generation enabled: {self.plots_dir}")
        
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        self.epoch_start_time = time.time()
        
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        pass
    
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        # Store metrics
        epoch_time = time.time() - getattr(self, 'epoch_start_time', time.time())
        
        self.metrics_history['train_loss'].append(epoch_metrics.get('train_loss', 0.0))
        self.metrics_history['train_accuracy'].append(epoch_metrics.get('train_accuracy', 0.0))
        self.metrics_history['val_loss'].append(epoch_metrics.get('val_loss', 0.0))
        self.metrics_history['val_accuracy'].append(epoch_metrics.get('val_accuracy', 0.0))
        self.metrics_history['epoch_times'].append(epoch_time)
        self.metrics_history['learning_rates'].append(epoch_metrics.get('learning_rate', 0.0))
        self.metrics_history['memory_usage'].append(epoch_metrics.get('memory_usage', 0.0))
        
        # Generate plots at specified frequency or if saving all epochs
        if self.save_all_epochs or (epoch % self.plot_frequency == 0) or epoch == 1:
            self._generate_training_plots(epoch, intermediate=True)
            
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        """Generate comprehensive final plots"""
        try:
            self._generate_final_plots(final_metrics)
            logger.info(f"📊 Final training plots saved to: {self.plots_dir}")
        except Exception as e:
            logger.error(f"❌ Failed to generate final plots: {e}")
    
    def _generate_training_plots(self, current_epoch: int, intermediate: bool = True):
        """Generate training progress plots"""
        try:
            if len(self.metrics_history['train_loss']) < 2:
                return  # Need at least 2 epochs for meaningful plots
                
            epochs = list(range(1, len(self.metrics_history['train_loss']) + 1))
            
            # Create main training plot
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'QuantumBaes Training Progress - Epoch {current_epoch}', fontsize=16, fontweight='bold')
            
            # Plot 1: Loss curves
            ax1.plot(epochs, self.metrics_history['train_loss'], 'b-', label='Training Loss', alpha=0.8)
            ax1.plot(epochs, self.metrics_history['val_loss'], 'r-', label='Validation Loss', alpha=0.8)
            ax1.set_title('Training & Validation Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Highlight concerning loss patterns
            if len(self.metrics_history['train_loss']) > 5:
                recent_train_loss = self.metrics_history['train_loss'][-5:]
                if max(recent_train_loss) - min(recent_train_loss) > 0.1:
                    ax1.text(0.7, 0.95, '⚠️ Loss Instability', transform=ax1.transAxes, 
                            bbox=dict(boxstyle="round", facecolor='yellow', alpha=0.7))
            
            # Plot 2: Accuracy curves
            ax2.plot(epochs, [acc * 100 for acc in self.metrics_history['train_accuracy']], 'b-', 
                    label='Training Accuracy', alpha=0.8)
            ax2.plot(epochs, [acc * 100 for acc in self.metrics_history['val_accuracy']], 'r-', 
                    label='Validation Accuracy', alpha=0.8)
            ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random Baseline (50%)')
            ax2.set_title('Training & Validation Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Highlight poor validation accuracy
            recent_val_acc = self.metrics_history['val_accuracy'][-1] if self.metrics_history['val_accuracy'] else 0
            if recent_val_acc < 0.4:  # Less than 40%
                ax2.text(0.7, 0.1, '⚠️ Poor Val Accuracy', transform=ax2.transAxes, 
                        bbox=dict(boxstyle="round", facecolor='red', alpha=0.7, color='white'))
            
            # Plot 3: Epoch timing
            ax3.plot(epochs, self.metrics_history['epoch_times'], 'g-', alpha=0.8)
            ax3.set_title('Training Speed (Time per Epoch)')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Time (seconds)')
            ax3.grid(True, alpha=0.3)
            
            avg_time = np.mean(self.metrics_history['epoch_times'])
            ax3.axhline(y=avg_time, color='orange', linestyle='--', alpha=0.7, 
                       label=f'Average: {avg_time:.1f}s')
            ax3.legend()
            
            # Plot 4: Learning rate and memory usage
            if self.metrics_history['learning_rates'] and any(lr > 0 for lr in self.metrics_history['learning_rates']):
                ax4_twin = ax4.twinx()
                
                # Learning rate
                lr_line = ax4.plot(epochs, self.metrics_history['learning_rates'], 'purple', 
                                  label='Learning Rate', alpha=0.8)
                ax4.set_xlabel('Epoch')
                ax4.set_ylabel('Learning Rate', color='purple')
                ax4.tick_params(axis='y', labelcolor='purple')
                
                # Memory usage
                if self.metrics_history['memory_usage'] and any(mem > 0 for mem in self.metrics_history['memory_usage']):
                    mem_line = ax4_twin.plot(epochs, self.metrics_history['memory_usage'], 'orange', 
                                            label='Memory Usage (%)', alpha=0.8)
                    ax4_twin.set_ylabel('Memory Usage (%)', color='orange')
                    ax4_twin.tick_params(axis='y', labelcolor='orange')
                    
                    # Combined legend
                    lines1, labels1 = ax4.get_legend_handles_labels()
                    lines2, labels2 = ax4_twin.get_legend_handles_labels()
                    ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
                else:
                    ax4.legend()
                    
                ax4.set_title('Learning Rate & Memory Usage')
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'Learning Rate data not available', 
                        transform=ax4.transAxes, ha='center', va='center')
                ax4.set_title('Learning Rate (Not Available)')
            
            plt.tight_layout()
            
            # Save plot
            if intermediate:
                plot_path = self.plots_dir / f"training_progress_epoch_{current_epoch:03d}.png"
            else:
                plot_path = self.plots_dir / "training_progress.png"
                
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"📊 Training plot saved: {plot_path.name}")
            
        except Exception as e:
            logger.error(f"❌ Failed to generate training plot: {e}")
            plt.close('all')  # Clean up any open figures
    
    def _generate_final_plots(self, final_metrics: Dict[str, Any]):
        """Generate comprehensive final analysis plots"""
        if len(self.metrics_history['train_loss']) < 2:
            logger.warning("⚠️ Insufficient data for final plots")
            return
            
        epochs = list(range(1, len(self.metrics_history['train_loss']) + 1))
        
        # 1. Main training summary plot
        self._generate_training_plots(len(epochs), intermediate=False)
        
        # 2. Detailed loss analysis
        self._generate_loss_analysis_plot(epochs)
        
        # 3. Accuracy analysis with instability detection
        self._generate_accuracy_analysis_plot(epochs)
        
        # 4. Performance metrics dashboard
        self._generate_performance_dashboard(epochs, final_metrics)
        
    def _generate_loss_analysis_plot(self, epochs):
        """Generate detailed loss analysis plot"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            fig.suptitle('Loss Analysis - Training Stability Assessment', fontsize=14, fontweight='bold')
            
            # Plot 1: Loss curves with moving average
            train_loss = self.metrics_history['train_loss']
            val_loss = self.metrics_history['val_loss']
            
            ax1.plot(epochs, train_loss, 'b-', alpha=0.6, label='Training Loss')
            ax1.plot(epochs, val_loss, 'r-', alpha=0.6, label='Validation Loss')
            
            # Add moving averages if enough data
            if len(epochs) >= 5:
                window = min(5, len(epochs) // 3)
                train_ma = np.convolve(train_loss, np.ones(window)/window, mode='valid')
                val_ma = np.convolve(val_loss, np.ones(window)/window, mode='valid')
                ma_epochs = epochs[window-1:]
                
                ax1.plot(ma_epochs, train_ma, 'b-', linewidth=3, label=f'Train MA({window})')
                ax1.plot(ma_epochs, val_ma, 'r-', linewidth=3, label=f'Val MA({window})')
            
            ax1.set_title('Loss Curves with Smoothing')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_yscale('log')  # Log scale often better for loss visualization
            
            # Plot 2: Loss difference and volatility
            if len(epochs) > 1:
                loss_diff = np.diff(train_loss)
                val_loss_diff = np.diff(val_loss)
                
                ax2.plot(epochs[1:], loss_diff, 'b-', alpha=0.7, label='Train Loss Change')
                ax2.plot(epochs[1:], val_loss_diff, 'r-', alpha=0.7, label='Val Loss Change')
                ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
                
                # Highlight instability periods
                instability_threshold = np.std(loss_diff) * 2
                unstable_epochs = [i for i, diff in enumerate(loss_diff, 1) if abs(diff) > instability_threshold]
                
                if unstable_epochs:
                    ax2.scatter([epochs[i] for i in unstable_epochs], 
                              [loss_diff[i-1] for i in unstable_epochs],
                              color='orange', s=50, alpha=0.8, label='Instability', zorder=5)
                    
                    ax2.text(0.02, 0.98, f'Unstable epochs: {len(unstable_epochs)}', 
                            transform=ax2.transAxes, va='top', 
                            bbox=dict(boxstyle="round", facecolor='yellow', alpha=0.7))
                
                ax2.set_title('Loss Change Analysis')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Loss Change')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.plots_dir / "loss_analysis.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"❌ Failed to generate loss analysis plot: {e}")
            plt.close('all')
    
    def _generate_accuracy_analysis_plot(self, epochs):
        """Generate accuracy analysis with instability detection"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            fig.suptitle('Accuracy Analysis - Model Performance Assessment', fontsize=14, fontweight='bold')
            
            train_acc = [acc * 100 for acc in self.metrics_history['train_accuracy']]
            val_acc = [acc * 100 for acc in self.metrics_history['val_accuracy']]
            
            # Plot 1: Accuracy with key thresholds
            ax1.plot(epochs, train_acc, 'b-', alpha=0.8, label='Training Accuracy')
            ax1.plot(epochs, val_acc, 'r-', alpha=0.8, label='Validation Accuracy')
            
            # Add threshold lines
            ax1.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random (50%)')
            ax1.axhline(y=37.18, color='orange', linestyle='--', alpha=0.5, label='FAKE Class % (~37%)')
            ax1.axhline(y=62.82, color='green', linestyle='--', alpha=0.5, label='REAL Class % (~63%)')
            
            # Highlight concerning validation drops
            instability_threshold = 40.0  # 40% accuracy threshold
            unstable_points = [(i, acc) for i, acc in enumerate(val_acc) if acc < instability_threshold]
            
            if unstable_points:
                unstable_epochs, unstable_accs = zip(*unstable_points)
                unstable_epochs = [epochs[i] for i in unstable_epochs]
                ax1.scatter(unstable_epochs, unstable_accs, color='red', s=60, alpha=0.8, 
                           marker='x', label=f'Unstable (<{instability_threshold}%)', zorder=5)
                
                ax1.text(0.02, 0.02, f'⚠️ {len(unstable_points)} unstable epochs detected', 
                        transform=ax1.transAxes, va='bottom',
                        bbox=dict(boxstyle="round", facecolor='red', alpha=0.7, color='white'))
            
            ax1.set_title('Accuracy Progress with Thresholds')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy (%)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 100)
            
            # Plot 2: Accuracy gap analysis
            acc_gap = [train - val for train, val in zip(train_acc, val_acc)]
            
            ax2.plot(epochs, acc_gap, 'purple', alpha=0.8, linewidth=2)
            ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
            ax2.fill_between(epochs, acc_gap, alpha=0.3, color='purple')
            
            # Highlight overfitting (large positive gap)
            overfitting_threshold = 10.0  # 10% gap
            overfitting_epochs = [i for i, gap in enumerate(acc_gap) if gap > overfitting_threshold]
            
            if overfitting_epochs:
                ax2.scatter([epochs[i] for i in overfitting_epochs], 
                           [acc_gap[i] for i in overfitting_epochs],
                           color='red', s=50, alpha=0.8, label='Potential Overfitting', zorder=5)
                
                ax2.text(0.02, 0.98, f'⚠️ Overfitting risk: {len(overfitting_epochs)} epochs', 
                        transform=ax2.transAxes, va='top',
                        bbox=dict(boxstyle="round", facecolor='red', alpha=0.7, color='white'))
            
            ax2.set_title('Train-Val Accuracy Gap (Overfitting Analysis)')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy Gap (%)')
            ax2.grid(True, alpha=0.3)
            if overfitting_epochs:
                ax2.legend()
            
            plt.tight_layout()
            plt.savefig(self.plots_dir / "accuracy_analysis.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"❌ Failed to generate accuracy analysis plot: {e}")
            plt.close('all')
    
    def _generate_performance_dashboard(self, epochs, final_metrics):
        """Generate performance metrics dashboard"""
        try:
            fig = plt.figure(figsize=(16, 10))
            fig.suptitle(f'QuantumBaes Training Dashboard - {self.model_type.upper()} Model', 
                        fontsize=16, fontweight='bold')
            
            # Create grid layout
            gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
            
            # 1. Training summary box
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.axis('off')
            
            final_train_acc = self.metrics_history['train_accuracy'][-1] * 100
            final_val_acc = self.metrics_history['val_accuracy'][-1] * 100
            best_val_acc = max(self.metrics_history['val_accuracy']) * 100
            total_epochs = len(epochs)
            total_time = final_metrics.get('total_time', sum(self.metrics_history['epoch_times']))
            
            summary_text = f"""TRAINING SUMMARY
────────────────
Total Epochs: {total_epochs}
Final Train Acc: {final_train_acc:.1f}%
Final Val Acc: {final_val_acc:.1f}%
Best Val Acc: {best_val_acc:.1f}%
Total Time: {total_time/60:.1f} min
Avg Time/Epoch: {total_time/total_epochs:.1f}s"""
            
            ax1.text(0.05, 0.95, summary_text, transform=ax1.transAxes, fontsize=10, 
                    fontfamily='monospace', va='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
            
            # 2. Loss progression
            ax2 = fig.add_subplot(gs[0, 1:])
            ax2.plot(epochs, self.metrics_history['train_loss'], 'b-', label='Train', alpha=0.8)
            ax2.plot(epochs, self.metrics_history['val_loss'], 'r-', label='Validation', alpha=0.8)
            ax2.set_title('Loss Progression')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_yscale('log')
            
            # 3. Accuracy progression
            ax3 = fig.add_subplot(gs[1, :])
            train_acc_pct = [acc * 100 for acc in self.metrics_history['train_accuracy']]
            val_acc_pct = [acc * 100 for acc in self.metrics_history['val_accuracy']]
            
            ax3.plot(epochs, train_acc_pct, 'b-', label='Training Accuracy', alpha=0.8, linewidth=2)
            ax3.plot(epochs, val_acc_pct, 'r-', label='Validation Accuracy', alpha=0.8, linewidth=2)
            
            # Add reference lines
            ax3.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random (50%)')
            ax3.axhline(y=37.18, color='orange', linestyle=':', alpha=0.7, label='FAKE Class (~37%)')
            
            # Highlight instability
            unstable_epochs = [i for i, acc in enumerate(val_acc_pct) if acc < 40]
            if unstable_epochs:
                ax3.scatter([epochs[i] for i in unstable_epochs], 
                           [val_acc_pct[i] for i in unstable_epochs],
                           color='red', s=40, alpha=0.8, marker='x', zorder=5)
                
                ax3.text(0.02, 0.98, f'⚠️ {len(unstable_epochs)} unstable epochs', 
                        transform=ax3.transAxes, va='top',
                        bbox=dict(boxstyle="round", facecolor='red', alpha=0.7, color='white'))
            
            ax3.set_title('Accuracy Progression with Stability Analysis')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Accuracy (%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            ax3.set_ylim(0, 100)
            
            # 4. Training speed analysis
            ax4 = fig.add_subplot(gs[2, 0])
            ax4.plot(epochs, self.metrics_history['epoch_times'], 'g-', alpha=0.8)
            avg_time = np.mean(self.metrics_history['epoch_times'])
            ax4.axhline(y=avg_time, color='orange', linestyle='--', alpha=0.7)
            ax4.set_title(f'Epoch Times\n(Avg: {avg_time:.1f}s)')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Time (s)')
            ax4.grid(True, alpha=0.3)
            
            # 5. Model health indicators
            ax5 = fig.add_subplot(gs[2, 1])
            ax5.axis('off')
            
            # Calculate health metrics
            val_stability = 1 - (len(unstable_epochs) / len(epochs)) if epochs else 0
            improvement = (val_acc_pct[-1] - val_acc_pct[0]) if len(val_acc_pct) > 1 else 0
            convergence = 1 - (np.std(val_acc_pct[-5:]) / 100) if len(val_acc_pct) >= 5 else 0.5
            
            health_metrics = [
                ("Stability", val_stability, "green" if val_stability > 0.8 else "orange" if val_stability > 0.6 else "red"),
                ("Improvement", max(0, improvement/50), "green" if improvement > 5 else "orange" if improvement > 0 else "red"),
                ("Convergence", max(0, convergence), "green" if convergence > 0.8 else "orange" if convergence > 0.5 else "red")
            ]
            
            y_pos = [0.8, 0.5, 0.2]
            for i, (metric, value, color) in enumerate(health_metrics):
                ax5.barh(y_pos[i], value, color=color, alpha=0.7, height=0.15)
                ax5.text(1.05, y_pos[i], f"{metric}: {value:.1%}", va='center', fontsize=10)
            
            ax5.set_xlim(0, 1.5)
            ax5.set_ylim(0, 1)
            ax5.set_title('Model Health Metrics')
            
            # 6. Timestamp and model info
            ax6 = fig.add_subplot(gs[2, 2])
            ax6.axis('off')
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            model_info = f"""MODEL INFO
──────────
Type: {self.model_type}
Generated: {timestamp}
Framework: PyTorch + TorchQuantum
Status: {"✅ Stable" if val_stability > 0.8 else "⚠️ Unstable"}

Dataset: Audio Deepfake Detection
Classes: REAL (63%), FAKE (37%)"""
            
            ax6.text(0.05, 0.95, model_info, transform=ax6.transAxes, fontsize=9,
                    fontfamily='monospace', va='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8))
            
            plt.savefig(self.plots_dir / "training_dashboard.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"❌ Failed to generate performance dashboard: {e}")
            plt.close('all')


class CallbackManager:
    """Manages multiple training callbacks"""
    
    def __init__(self, callbacks: List[TrainingCallback] = None):
        self.callbacks = callbacks or []
        
    def add_callback(self, callback: TrainingCallback) -> None:
        """Add a callback to the manager"""
        self.callbacks.append(callback)
        
    def on_train_start(self, config: Dict[str, Any], model: torch.nn.Module) -> None:
        for callback in self.callbacks:
            callback.on_train_start(config, model)
            
    def on_epoch_start(self, epoch: int, config: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_epoch_start(epoch, config)
            
    def on_batch_end(self, batch_idx: int, batch_metrics: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_batch_end(batch_idx, batch_metrics)
            
    def on_epoch_end(self, epoch: int, epoch_metrics: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, epoch_metrics)
            
    def on_train_end(self, final_metrics: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_train_end(final_metrics)


def create_default_callbacks(config: Dict[str, Any], output_dir: str) -> CallbackManager:
    """Create default set of callbacks based on configuration"""
    callbacks = []
    
    # Always include progress logger
    callbacks.append(ProgressLoggerCallback(log_frequency=10))
    
    # Add model checkpointing if enabled
    if config.get('logging', {}).get('save_model_checkpoints', True):
        checkpoint_freq = config.get('logging', {}).get('checkpoint_frequency', 5)
        callbacks.append(ModelCheckpointCallback(
            save_dir=f"{output_dir}/checkpoints",
            save_frequency=checkpoint_freq,
            save_best_only=True
        ))
    
    # Add metrics tracking if enabled
    if config.get('logging', {}).get('track_experiments', True):
        metrics_path = f"{output_dir}/training_metrics.json"
        callbacks.append(MetricsTrackerCallback(export_path=metrics_path))
    
    # Add automatic plot generation if enabled (default: True)
    if config.get('logging', {}).get('generate_plots', True):
        plot_frequency = config.get('logging', {}).get('plot_frequency', 5)
        save_all_epochs = config.get('logging', {}).get('save_all_epoch_plots', False)
        callbacks.append(PlotGeneratorCallback(
            output_dir=output_dir,
            plot_frequency=plot_frequency,
            save_all_epochs=save_all_epochs
        ))
    
    return CallbackManager(callbacks)

