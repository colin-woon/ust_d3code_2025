"""
Speech-to-Text processor using OpenAI Whisper.
Handles audio conversion and transcription with robust error handling.
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import tempfile
import traceback

import numpy as np
import librosa

# Try to import whisper, with fallback options
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    logging.warning("OpenAI Whisper not available. Install with: pip install openai-whisper")

logger = logging.getLogger(__name__)


class STTProcessor:
    """Speech-to-Text processor with Whisper integration."""

    def __init__(self, model_size: str = "base", language: str = "en", device: str = "cpu"):
        """
        Initialize STT processor.

        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
            language: Language code for transcription
            device: Device to run model on (cpu, cuda)
        """
        self.model_size = model_size
        self.language = language
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load Whisper model with error handling."""
        if not WHISPER_AVAILABLE:
            raise RuntimeError("Whisper is not installed. Please install openai-whisper.")

        try:
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {str(e)}")
            raise RuntimeError(f"Failed to load Whisper model: {str(e)}")

    def process_audio(self, audio_path: str) -> Tuple[Dict, float]:
        """
        Process audio file and return transcript with timing.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (transcript_data, processing_time)
            transcript_data contains:
                - text: Full transcript
                - segments: List of segments with timestamps
                - language: Detected language
                - confidence: Average confidence score
        """
        if not self.model:
            raise RuntimeError("Whisper model not loaded")

        start_time = time.time()

        try:
            # Validate audio file
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            # Check file size (max 10MB)
            file_size = os.path.getsize(audio_path) / (1024 * 1024)  # Convert to MB
            if file_size > 10:
                raise ValueError(f"Audio file too large: {file_size:.2f}MB (max 10MB)")

            # Convert audio to proper format for Whisper
            logger.info(f"Processing audio file: {audio_path}")
            audio_data = self._prepare_audio(audio_path)

            # Transcribe with Whisper
            logger.info("Starting transcription...")
            result = self.model.transcribe(
                audio_data,
                language=self.language,
                task="transcribe",
                verbose=False,
                temperature=0.0,  # Deterministic output
                no_speech_threshold=0.6,
                logprob_threshold=-1.0
            )

            # Calculate average confidence from segments
            segments = result.get("segments", [])
            if segments:
                avg_confidence = np.mean([
                    seg.get("avg_logprob", 0) for seg in segments if "avg_logprob" in seg
                ])
                # Convert log probability to confidence (0-1)
                confidence = min(1.0, max(0.0, 1.0 + avg_confidence / 2))
            else:
                confidence = 0.5

            processing_time = time.time() - start_time

            # Format response
            transcript_data = {
                "text": result.get("text", "").strip(),
                "segments": [
                    {
                        "id": seg.get("id"),
                        "start": seg.get("start", 0),
                        "end": seg.get("end", 0),
                        "text": seg.get("text", "").strip(),
                        "confidence": min(1.0, max(0.0, 1.0 + seg.get("avg_logprob", 0) / 2))
                    }
                    for seg in segments
                ],
                "language": result.get("language", self.language),
                "confidence": confidence
            }

            logger.info(f"Transcription completed in {processing_time:.2f}s")
            return transcript_data, processing_time

        except Exception as e:
            logger.error(f"STT processing failed: {str(e)}")
            logger.error(traceback.format_exc())
            raise RuntimeError(f"Speech-to-text processing failed: {str(e)}")

    def _prepare_audio(self, audio_path: str) -> np.ndarray:
        """
        Prepare audio for Whisper processing.
        Convert to 16kHz mono as required by Whisper.

        Args:
            audio_path: Path to audio file

        Returns:
            Audio data as numpy array
        """
        try:
            # Load audio with librosa (handles multiple formats)
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)

            # Normalize audio
            if audio.max() > 1.0:
                audio = audio / np.abs(audio).max()

            return audio

        except Exception as e:
            logger.error(f"Audio preparation failed: {str(e)}")
            raise ValueError(f"Failed to prepare audio: {str(e)}")

    def validate_audio(self, audio_path: str) -> bool:
        """
        Validate audio file before processing.

        Args:
            audio_path: Path to audio file

        Returns:
            True if valid, raises exception otherwise
        """
        # Check file exists
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Check file extension
        valid_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.opus']
        file_ext = Path(audio_path).suffix.lower()
        if file_ext not in valid_extensions:
            raise ValueError(f"Unsupported audio format: {file_ext}")

        # Check file size
        file_size = os.path.getsize(audio_path) / (1024 * 1024)  # MB
        if file_size > 10:
            raise ValueError(f"Audio file too large: {file_size:.2f}MB (max 10MB)")

        return True


# Factory function for creating STT processor
def create_stt_processor(config: Dict) -> STTProcessor:
    """
    Create STT processor from configuration.

    Args:
        config: Configuration dictionary with whisper settings

    Returns:
        Configured STTProcessor instance
    """
    whisper_config = config.get("guardian", {}).get("whisper", {})
    return STTProcessor(
        model_size=whisper_config.get("model_size", "base"),
        language=whisper_config.get("language", "en"),
        device=whisper_config.get("device", "cpu")
    )