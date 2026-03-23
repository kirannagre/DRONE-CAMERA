"""
Flask Web Server for Streaming Processed Video
Provides MJPEG streaming endpoint for web and mobile clients
"""

import cv2
import numpy as np
from flask import Flask, Response, render_template_string, jsonify
import threading
import time
import logging
from typing import Optional, Callable
import io
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoStreamer:
    """
    Video streaming handler for Flask web server
    """
    
    def __init__(self, host: str = "0.0.0.0", port: int = 5000):
        """
        Initialize video streamer
        
        Args:
            host: Server host address
            port: Server port
        """
        self.host = host
        self.port = port
        self.app = Flask(__name__)
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_detections = []
        self.stream_stats = {
            'fps': 0,
            'viewers': 0,
            'start_time': time.time(),
            'frames_served': 0
        }
        self.is_streaming = False
        self.frame_callback = None
        
        self._setup_routes()
        
    def _setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            """Main page with video viewer"""
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Drone Surveillance System</title>
                <style>
                    body {
                        margin: 0;
                        padding: 20px;
                        font-family: Arial, sans-serif;
                        background: #1a1a1a;
                        color: white;
                    }
                    .container {
                        max-width: 1200px;
                        margin: 0 auto;
                    }
                    .header {
                        text-align: center;
                        margin-bottom: 20px;
                    }
                    .video-container {
                        position: relative;
                        background: #000;
                        border-radius: 10px;
                        overflow: hidden;
                        margin-bottom: 20px;
                    }
                    .video-stream {
                        width: 100%;
                        height: auto;
                        display: block;
                    }
                    .stats {
                        position: absolute;
                        top: 10px;
                        left: 10px;
                        background: rgba(0,0,0,0.7);
                        padding: 10px;
                        border-radius: 5px;
                        font-size: 14px;
                    }
                    .controls {
                        display: flex;
                        gap: 10px;
                        justify-content: center;
                        margin-bottom: 20px;
                    }
                    .btn {
                        padding: 10px 20px;
                        background: #007bff;
                        color: white;
                        border: none;
                        border-radius: 5px;
                        cursor: pointer;
                        font-size: 16px;
                    }
                    .btn:hover {
                        background: #0056b3;
                    }
                    .btn.danger {
                        background: #dc3545;
                    }
                    .btn.danger:hover {
                        background: #c82333;
                    }
                    .info-panel {
                        background: #2a2a2a;
                        padding: 20px;
                        border-radius: 10px;
                    }
                    .detection-list {
                        max-height: 200px;
                        overflow-y: auto;
                    }
                    .detection-item {
                        background: #333;
                        margin: 5px 0;
                        padding: 10px;
                        border-radius: 5px;
                        border-left: 4px solid #007bff;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="header">
                        <h1>🚁 Drone Surveillance System</h1>
                        <p>Real-time Object Detection & Streaming</p>
                    </div>
                    
                    <div class="video-container">
                        <img src="/video_feed" class="video-stream" alt="Video Stream">
                        <div class="stats" id="stats">
                            FPS: <span id="fps">0</span> | 
                            Viewers: <span id="viewers">0</span> | 
                            Runtime: <span id="runtime">0:00</span>
                        </div>
                    </div>
                    
                    <div class="controls">
                        <button class="btn" onclick="toggleStream()">Toggle Stream</button>
                        <button class="btn" onclick="refreshStats()">Refresh Stats</button>
                        <button class="btn danger" onclick="takeSnapshot()">📸 Snapshot</button>
                    </div>
                    
                    <div class="info-panel">
                        <h3>📊 System Information</h3>
                        <div id="system-info">
                            <p>Stream Status: <span id="stream-status">Loading...</span></p>
                            <p>Last Detection: <span id="last-detection">None</span></p>
                        </div>
                        
                        <h3>🎯 Recent Detections</h3>
                        <div class="detection-list" id="detection-list">
                            <p>Waiting for detections...</p>
                        </div>
                    </div>
                </div>
                
                <script>
                    let isStreaming = true;
                    
                    function updateStats() {
                        fetch('/stats')
                            .then(response => response.json())
                            .then(data => {
                                document.getElementById('fps').textContent = data.fps.toFixed(1);
                                document.getElementById('viewers').textContent = data.viewers;
                                
                                const runtime = Math.floor((Date.now() / 1000) - data.start_time);
                                const minutes = Math.floor(runtime / 60);
                                const seconds = runtime % 60;
                                document.getElementById('runtime').textContent = 
                                    `${minutes}:${seconds.toString().padStart(2, '0')}`;
                                
                                document.getElementById('stream-status').textContent = 
                                    data.is_streaming ? 'Active' : 'Inactive';
                                
                                // Update detections
                                const detectionList = document.getElementById('detection-list');
                                if (data.detections && data.detections.length > 0) {
                                    detectionList.innerHTML = data.detections
                                        .map(d => `<div class="detection-item">
                                            <strong>${d.class_name}</strong> - 
                                            ${(d.confidence * 100).toFixed(1)}%
                                        </div>`)
                                        .join('');
                                    
                                    document.getElementById('last-detection').textContent = 
                                        data.detections[0].class_name;
                                }
                            })
                            .catch(error => console.error('Stats update error:', error));
                    }
                    
                    function toggleStream() {
                        isStreaming = !isStreaming;
                        const img = document.querySelector('.video-stream');
                        img.src = isStreaming ? '/video_feed' : '';
                        img.style.display = isStreaming ? 'block' : 'none';
                    }
                    
                    function refreshStats() {
                        updateStats();
                    }
                    
                    function takeSnapshot() {
                        fetch('/snapshot')
                            .then(response => response.blob())
                            .then(blob => {
                                const url = URL.createObjectURL(blob);
                                const a = document.createElement('a');
                                a.href = url;
                                a.download = `snapshot_${Date.now()}.jpg`;
                                a.click();
                                URL.revokeObjectURL(url);
                            })
                            .catch(error => console.error('Snapshot error:', error));
                    }
                    
                    // Update stats every second
                    setInterval(updateStats, 1000);
                    updateStats();
                </script>
            </body>
            </html>
            """
            return html
            
        @self.app.route('/video_feed')
        def video_feed():
            """Video streaming endpoint"""
            return Response(
                self._generate_frames(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
            
        @self.app.route('/stats')
        def get_stats():
            """Get streaming statistics"""
            return jsonify(self.stream_stats)
            
        @self.app.route('/snapshot')
        def snapshot():
            """Take and return a snapshot"""
            with self.frame_lock:
                if self.latest_frame is not None:
                    # Convert frame to JPEG
                    _, buffer = cv2.imencode('.jpg', self.latest_frame)
                    frame_bytes = buffer.tobytes()
                    
                    return Response(
                        frame_bytes,
                        mimetype='image/jpeg',
                        headers={
                            'Content-Disposition': f'attachment; filename=snapshot_{int(time.time())}.jpg'
                        }
                    )
            
            return Response("No frame available", status=404)
            
        @self.app.route('/api/detections')
        def get_detections():
            """Get latest detections"""
            with self.frame_lock:
                return jsonify({
                    'detections': self.latest_detections,
                    'timestamp': time.time()
                })
                
    def _generate_frames(self):
        """Generate frames for MJPEG streaming"""
        while self.is_streaming:
            with self.frame_lock:
                if self.latest_frame is not None:
                    # Encode frame as JPEG
                    _, buffer = cv2.imencode('.jpg', self.latest_frame, 
                                           [cv2.IMWRITE_JPEG_QUALITY, 85])
                    frame_bytes = buffer.tobytes()
                    
                    # Yield frame in MJPEG format
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    
                    self.stream_stats['frames_served'] += 1
                    
            time.sleep(0.033)  # ~30 FPS
            
    def update_frame(self, frame: np.ndarray, detections: list = None):
        """
        Update the latest frame for streaming
        
        Args:
            frame: New video frame
            detections: List of detection objects
        """
        with self.frame_lock:
            self.latest_frame = frame.copy() if frame is not None else None
            self.latest_detections = detections or []
            
            # Update FPS
            current_time = time.time()
            if hasattr(self, '_last_fps_update'):
                time_diff = current_time - self._last_fps_update
                if time_diff >= 1.0:
                    self.stream_stats['fps'] = self.stream_stats.get('frame_count', 0) / time_diff
                    self.stream_stats['frame_count'] = 0
                    self._last_fps_update = current_time
                else:
                    self.stream_stats['frame_count'] = self.stream_stats.get('frame_count', 0) + 1
            else:
                self._last_fps_update = current_time
                self.stream_stats['frame_count'] = 0
                
    def start(self, debug: bool = False):
        """
        Start the Flask server
        
        Args:
            debug: Enable debug mode
        """
        self.is_streaming = True
        self.stream_stats['start_time'] = time.time()
        
        logger.info(f"Starting web server on http://{self.host}:{self.port}")
        
        # Run in separate thread to avoid blocking
        def run_server():
            self.app.run(host=self.host, port=self.port, debug=debug, threaded=True)
            
        self.server_thread = threading.Thread(target=run_server, daemon=True)
        self.server_thread.start()
        
        return self
        
    def stop(self):
        """Stop the streaming server"""
        self.is_streaming = False
        logger.info("Web server stopped")
        
    def get_url(self) -> str:
        """Get the server URL"""
        return f"http://{self.host}:{self.port}"


class StreamManager:
    """
    Manages multiple video streams and provides unified interface
    """
    
    def __init__(self):
        self.streamers = {}
        self.active_streamer = None
        
    def create_streamer(self, name: str, host: str = "0.0.0.0", port: int = 5000) -> VideoStreamer:
        """
        Create a new video streamer
        
        Args:
            name: Streamer name/ID
            host: Server host
            port: Server port
            
        Returns:
            VideoStreamer instance
        """
        if name in self.streamers:
            logger.warning(f"Stream '{name}' already exists")
            return self.streamers[name]
            
        streamer = VideoStreamer(host, port)
        self.streamers[name] = streamer
        
        if self.active_streamer is None:
            self.active_streamer = streamer
            
        return streamer
        
    def get_active_streamer(self) -> Optional[VideoStreamer]:
        """Get the currently active streamer"""
        return self.active_streamer
        
    def set_active_streamer(self, name: str):
        """Set the active streamer by name"""
        if name in self.streamers:
            self.active_streamer = self.streamers[name]
        else:
            logger.error(f"Stream '{name}' not found")
            
    def stop_all(self):
        """Stop all streamers"""
        for streamer in self.streamers.values():
            streamer.stop()
        self.streamers.clear()
        self.active_streamer = None


if __name__ == "__main__":
    # Test video streamer
    print("Testing Video Streamer...")
    
    try:
        streamer = VideoStreamer()
        
        # Create a test frame
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(test_frame, "Test Stream", (200, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Update frame
        streamer.update_frame(test_frame)
        
        print(f"✓ Streamer created successfully")
        print(f"✓ Server URL: {streamer.get_url()}")
        print(f"✓ Starting server...")
        
        # Start server (this will block)
        # streamer.start(debug=True)
        
        print("✓ Streamer test completed")
        
    except Exception as e:
        print(f"✗ Streamer test failed: {e}")
