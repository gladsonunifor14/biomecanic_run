"""biomech – análise biomecânica de corrida a partir de vídeo 2D."""
from .config import ProcessingConfig, REFERENCES
from .video_processor import VideoAnalyzer

__all__ = ["ProcessingConfig", "REFERENCES", "VideoAnalyzer"]
__version__ = "0.1.0"
