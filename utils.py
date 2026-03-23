"""
Utility functions for drone surveillance system
Includes helper functions for image processing, performance monitoring, and system utilities
"""

import cv2
import numpy as np
import time
import os
import json
import logging
from typing import Tuple, List, Dict, Optional, Union
from datetime import datetime
import threading

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """
    Performance monitoring utility for tracking FPS, memory usage, and processing times
    """
    
    def __init__(self, window_size: int = 30):
        """
        Initialize performance monitor
        
        Args:
            window_size: Number of samples to average over
        """
        self.window_size = window_size
        self.frame_times = []
        self.detection_times = []
        self.last_frame_time = time.time()
        self.frame_count = 0
        self.start_time = time.time()
        self.lock = threading.Lock()
        
    def update_frame_time(self):
        """Record frame processing time"""
        current_time = time.time()
        frame_time = current_time - self.last_frame_time
        
        with self.lock:
            self.frame_times.append(frame_time)
            if len(self.frame_times) > self.window_size:
                self.frame_times.pop(0)
                
        self.last_frame_time = current_time
        self.frame_count += 1
        
    def update_detection_time(self, detection_time: float):
        """Record detection processing time"""
        with self.lock:
            self.detection_times.append(detection_time)
            if len(self.detection_times) > self.window_size:
                self.detection_times.pop(0)
                
    def get_fps(self) -> float:
        """Get current FPS"""
        with self.lock:
            if len(self.frame_times) < 2:
                return 0.0
                
            avg_frame_time = sum(self.frame_times) / len(self.frame_times)
            return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
            
    def get_avg_detection_time(self) -> float:
        """Get average detection time"""
        with self.lock:
            if not self.detection_times:
                return 0.0
            return sum(self.detection_times) / len(self.detection_times)
            
    def get_stats(self) -> Dict:
        """Get comprehensive performance statistics"""
        with self.lock:
            runtime = time.time() - self.start_time
            
            return {
                'fps': self.get_fps(),
                'avg_detection_time': self.get_avg_detection_time(),
                'total_frames': self.frame_count,
                'runtime_seconds': runtime,
                'avg_frame_time': sum(self.frame_times) / len(self.frame_times) if self.frame_times else 0.0
            }
            
    def reset(self):
        """Reset all statistics"""
        with self.lock:
            self.frame_times.clear()
            self.detection_times.clear()
            self.frame_count = 0
            self.start_time = time.time()
            self.last_frame_time = time.time()


class FrameProcessor:
    """
    Utility class for frame processing operations
    """
    
    @staticmethod
    def resize_frame(frame: np.ndarray, target_size: Tuple[int, int] = (640, 480), 
                     maintain_aspect_ratio: bool = True) -> np.ndarray:
        """
        Resize frame to target size
        
        Args:
            frame: Input frame
            target_size: Target (width, height)
            maintain_aspect_ratio: Whether to maintain aspect ratio
            
        Returns:
            Resized frame
        """
        if maintain_aspect_ratio:
            h, w = frame.shape[:2]
            target_w, target_h = target_size
            
            # Calculate scaling factor
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            
            # Resize frame
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            # Create black canvas and center the resized frame
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
            
            return canvas
        else:
            return cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)
            
    @staticmethod
    def add_info_overlay(frame: np.ndarray, info: Dict[str, Union[str, float, int]], 
                       position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        Add information overlay to frame
        
        Args:
            frame: Input frame
            info: Dictionary of information to display
            position: Top-left position of text
            
        Returns:
            Frame with overlay
        """
        result = frame.copy()
        y_offset = position[1]
        
        for key, value in info.items():
            text = f"{key}: {value}"
            
            # Add semi-transparent background
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(
                result,
                (position[0] - 5, y_offset - text_h - 5),
                (position[0] + text_w + 5, y_offset + 5),
                (0, 0, 0),
                -1
            )
            
            # Add text
            cv2.putText(
                result,
                text,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            
            y_offset += text_h + 10
            
        return result
        
    @staticmethod
    def enhance_frame(frame: np.ndarray, brightness: float = 1.0, 
                     contrast: float = 1.0, saturation: float = 1.0) -> np.ndarray:
        """
        Enhance frame with brightness, contrast, and saturation adjustments
        
        Args:
            frame: Input frame
            brightness: Brightness factor (1.0 = no change)
            contrast: Contrast factor (1.0 = no change)
            saturation: Saturation factor (1.0 = no change)
            
        Returns:
            Enhanced frame
        """
        # Convert to float for calculations
        result = frame.astype(np.float32) / 255.0
        
        # Apply brightness and contrast
        result = result * contrast + (brightness - 1.0)
        result = np.clip(result, 0, 1)
        
        # Apply saturation
        if saturation != 1.0:
            gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
            gray = np.stack([gray] * 3, axis=-1)
            result = gray * (1 - saturation) + result * saturation
            
        return (result * 255).astype(np.uint8)


class VideoRecorder:
    """
    Video recording utility with automatic file naming
    """
    
    def __init__(self, output_dir: str = "recordings", fps: int = 30):
        """
        Initialize video recorder
        
        Args:
            output_dir: Directory to save recordings
            fps: Video FPS
        """
        self.output_dir = output_dir
        self.fps = fps
        self.writer = None
        self.is_recording = False
        self.current_file = None
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
    def start_recording(self, frame_size: Tuple[int, int], codec: str = 'mp4v') -> bool:
        """
        Start video recording
        
        Args:
            frame_size: Video frame size (width, height)
            codec: Video codec
            
        Returns:
            True if recording started successfully
        """
        if self.is_recording:
            logger.warning("Recording is already in progress")
            return False
            
        try:
            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.current_file = os.path.join(self.output_dir, f"recording_{timestamp}.mp4")
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*codec)
            self.writer = cv2.VideoWriter(
                self.current_file,
                fourcc,
                self.fps,
                frame_size
            )
            
            if self.writer.isOpened():
                self.is_recording = True
                logger.info(f"Recording started: {self.current_file}")
                return True
            else:
                logger.error("Failed to initialize video writer")
                return False
                
        except Exception as e:
            logger.error(f"Error starting recording: {e}")
            return False
            
    def write_frame(self, frame: np.ndarray):
        """Write frame to video file"""
        if self.is_recording and self.writer is not None:
            self.writer.write(frame)
            
    def stop_recording(self):
        """Stop video recording"""
        if self.is_recording and self.writer is not None:
            self.writer.release()
            self.writer = None
            self.is_recording = False
            logger.info(f"Recording saved: {self.current_file}")
            self.current_file = None
            
    def toggle_recording(self, frame_size: Tuple[int, int]) -> bool:
        """
        Toggle recording on/off
        
        Args:
            frame_size: Video frame size
            
        Returns:
            Current recording state
        """
        if self.is_recording:
            self.stop_recording()
            return False
        else:
            return self.start_recording(frame_size)
            
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.stop_recording()


class ConfigManager:
    """
    Configuration management utility
    """
    
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize config manager
        
        Args:
            config_file: Path to configuration file
        """
        self.config_file = config_file
        self.config = self._load_default_config()
        self.load_config()
        
    def _load_default_config(self) -> Dict:
        """Load default configuration"""
        return {
            "camera": {
                "stream_url": "http://192.168.4.1/stream",
                "retry_interval": 5,
                "max_retries": 10
            },
            "detection": {
                "model_name": "yolov8n.pt",
                "confidence_threshold": 0.5,
                "iou_threshold": 0.45,
                "target_classes": None,
                "frame_skip": 1
            },
            "display": {
                "window_size": (1280, 720),
                "show_fps": True,
                "show_stats": True,
                "target_frame_size": (640, 480)
            },
            "server": {
                "host": "0.0.0.0",
                "port": 5000,
                "enable_web_stream": True
            },
            "recording": {
                "output_dir": "recordings",
                "fps": 30,
                "codec": "mp4v"
            }
        }
        
    def load_config(self) -> bool:
        """
        Load configuration from file
        
        Returns:
            True if config loaded successfully
        """
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    file_config = json.load(f)
                    
                # Merge with default config
                self._merge_config(self.config, file_config)
                logger.info(f"Configuration loaded from {self.config_file}")
                return True
            else:
                logger.info("Config file not found, using defaults")
                self.save_config()
                return False
                
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return False
            
    def save_config(self) -> bool:
        """
        Save configuration to file
        
        Returns:
            True if config saved successfully
        """
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
            logger.info(f"Configuration saved to {self.config_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving config: {e}")
            return False
            
    def _merge_config(self, default: Dict, loaded: Dict):
        """Recursively merge loaded config with default config"""
        for key, value in loaded.items():
            if key in default and isinstance(default[key], dict) and isinstance(value, dict):
                self._merge_config(default[key], value)
            else:
                default[key] = value
                
    def get(self, key_path: str, default=None):
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Configuration key path (e.g., "camera.stream_url")
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
            
    def set(self, key_path: str, value):
        """
        Set configuration value using dot notation
        
        Args:
            key_path: Configuration key path
            value: Value to set
        """
        keys = key_path.split('.')
        config = self.config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
            
        config[keys[-1]] = value


def create_directories(directories: List[str]):
    """
    Create multiple directories if they don't exist
    
    Args:
        directories: List of directory paths
    """
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Directory ensured: {directory}")


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


def calculate_frame_size(frame: np.ndarray) -> Tuple[int, int]:
    """
    Calculate frame dimensions
    
    Args:
        frame: Input frame
        
    Returns:
        Tuple of (width, height)
    """
    height, width = frame.shape[:2]
    return (width, height)


if __name__ == "__main__":
    # Test utilities
    print("Testing Utilities...")
    
    # Test Performance Monitor
    monitor = PerformanceMonitor()
    monitor.update_frame_time()
    time.sleep(0.1)
    monitor.update_frame_time()
    
    stats = monitor.get_stats()
    print(f"✓ Performance Monitor: FPS={stats['fps']:.1f}")
    
    # Test Frame Processor
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    resized = FrameProcessor.resize_frame(test_frame, (320, 240))
    print(f"✓ Frame Processor: {test_frame.shape} -> {resized.shape}")
    
    # Test Config Manager
    config = ConfigManager()
    stream_url = config.get("camera.stream_url")
    print(f"✓ Config Manager: stream_url={stream_url}")
    
    print("✓ All utilities tested successfully")
