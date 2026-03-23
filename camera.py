"""
Camera module for handling WiFi camera streams
Supports MJPEG and RTSP streams with auto-retry functionality
"""

import cv2
import time
import threading
from typing import Optional, Callable
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WiFiCamera:
    """
    WiFi Camera stream handler with auto-retry and error handling
    """
    
    def __init__(self, stream_url: str, retry_interval: int = 5, max_retries: int = 10):
        """
        Initialize WiFi camera
        
        Args:
            stream_url: URL of the camera stream
            retry_interval: Seconds between connection retries
            max_retries: Maximum number of retry attempts
        """
        self.stream_url = stream_url
        self.retry_interval = retry_interval
        self.max_retries = max_retries
        self.cap = None
        self.is_connected = False
        self.is_running = False
        self.frame = None
        self.fps = 0
        self.last_frame_time = time.time()
        self.frame_count = 0
        self.lock = threading.Lock()
        self.error_callback = None
        
    def set_error_callback(self, callback: Callable[[str], None]):
        """Set callback function for error notifications"""
        self.error_callback = callback
        
    def connect(self) -> bool:
        """
        Connect to camera stream with retry logic
        
        Returns:
            bool: True if connection successful, False otherwise
        """
        retry_count = 0
        
        while retry_count < self.max_retries and self.is_running:
            try:
                logger.info(f"Attempting to connect to {self.stream_url} (Attempt {retry_count + 1}/{self.max_retries})")
                
                # Release previous capture if exists
                if self.cap is not None:
                    self.cap.release()
                    
                # Create new video capture
                self.cap = cv2.VideoCapture(self.stream_url)
                
                # Set buffer size to reduce latency
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Test connection by reading a frame
                ret, frame = self.cap.read()
                
                if ret and frame is not None:
                    self.is_connected = True
                    logger.info(f"Successfully connected to camera at {self.stream_url}")
                    return True
                else:
                    logger.warning(f"Failed to read frame from {self.stream_url}")
                    
            except Exception as e:
                logger.error(f"Connection error: {e}")
                
            retry_count += 1
            
            if retry_count < self.max_retries and self.is_running:
                logger.info(f"Retrying in {self.retry_interval} seconds...")
                time.sleep(self.retry_interval)
                
        self.is_connected = False
        error_msg = f"Failed to connect to camera after {self.max_retries} attempts"
        logger.error(error_msg)
        
        if self.error_callback:
            self.error_callback(error_msg)
            
        return False
        
    def start_stream(self) -> bool:
        """
        Start the camera stream in a separate thread
        
        Returns:
            bool: True if stream started successfully
        """
        if self.is_running:
            logger.warning("Camera stream is already running")
            return True
            
        self.is_running = True
        
        # Connect to camera
        if not self.connect():
            self.is_running = False
            return False
            
        # Start reading frames in separate thread
        self.thread = threading.Thread(target=self._read_frames, daemon=True)
        self.thread.start()
        
        return True
        
    def _read_frames(self):
        """Continuously read frames from camera"""
        while self.is_running and self.is_connected:
            try:
                ret, frame = self.cap.read()
                
                if ret and frame is not None:
                    with self.lock:
                        self.frame = frame.copy()
                        self.frame_count += 1
                        
                    # Calculate FPS
                    current_time = time.time()
                    if current_time - self.last_frame_time >= 1.0:
                        self.fps = self.frame_count / (current_time - self.last_frame_time)
                        self.frame_count = 0
                        self.last_frame_time = current_time
                        
                else:
                    logger.warning("Failed to read frame, attempting to reconnect...")
                    self.is_connected = False
                    self.connect()
                    
            except Exception as e:
                logger.error(f"Error reading frame: {e}")
                self.is_connected = False
                self.connect()
                
    def get_frame(self) -> Optional[object]:
        """
        Get the latest frame from camera
        
        Returns:
            numpy.ndarray or None: Latest frame if available
        """
        with self.lock:
            return self.frame.copy() if self.frame is not None else None
            
    def get_fps(self) -> float:
        """Get current FPS"""
        return self.fps
        
    def is_camera_connected(self) -> bool:
        """Check if camera is connected"""
        return self.is_connected
        
    def stop(self):
        """Stop the camera stream"""
        self.is_running = False
        self.is_connected = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            
        logger.info("Camera stream stopped")
        
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.stop()


def get_default_stream_urls() -> list:
    """
    Get list of common WiFi camera stream URLs
    
    Returns:
        list: List of common stream URLs
    """
    return [
        "http://192.168.4.1/stream",           # ESP32-CAM default
        "http://192.168.4.1:81/stream",        # ESP32-CAM alternative
        "http://192.168.0.1:8080/video",      # Generic IP camera
        "http://192.168.1.1:8080/video",      # Alternative IP camera
        "rtsp://192.168.4.1:554/stream",      # RTSP stream
        "http://192.168.4.1/capture",         # Single image endpoint
    ]


def test_camera_connection(stream_url: str, timeout: int = 10) -> bool:
    """
    Test connection to a camera stream
    
    Args:
        stream_url: URL of the camera stream
        timeout: Connection timeout in seconds
        
    Returns:
        bool: True if connection successful
    """
    try:
        cap = cv2.VideoCapture(stream_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            ret, frame = cap.read()
            if ret and frame is not None:
                cap.release()
                return True
            time.sleep(0.1)
            
        cap.release()
        return False
        
    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        return False


if __name__ == "__main__":
    # Test camera connection
    print("Testing camera connections...")
    
    for url in get_default_stream_urls():
        print(f"\nTesting: {url}")
        if test_camera_connection(url):
            print(f"✓ Connected to {url}")
            break
        else:
            print(f"✗ Failed to connect to {url}")
