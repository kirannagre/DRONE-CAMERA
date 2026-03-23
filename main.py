"""
Main Application Entry Point for Drone Surveillance System
Integrates camera, detection, display, and web streaming components
"""

import cv2
import argparse
import threading
import time
import signal
import sys
import logging
from typing import Optional

# Import our modules
from camera import WiFiCamera, get_default_stream_urls
from detector import YOLODetector, get_common_classes
from server import VideoStreamer
from utils import PerformanceMonitor, FrameProcessor, VideoRecorder, ConfigManager, format_time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DroneSurveillanceSystem:
    """
    Main drone surveillance system that coordinates all components
    """
    
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize the surveillance system
        
        Args:
            config_file: Path to configuration file
        """
        self.config = ConfigManager(config_file)
        self.is_running = False
        
        # Initialize components
        self.camera: Optional[WiFiCamera] = None
        self.detector: Optional[YOLODetector] = None
        self.streamer: Optional[VideoStreamer] = None
        self.recorder: Optional[VideoRecorder] = None
        self.performance_monitor = PerformanceMonitor()
        
        # Display settings
        self.window_name = "Drone Surveillance System"
        self.show_display = True
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def initialize(self, stream_url: str = None) -> bool:
        """
        Initialize all system components
        
        Args:
            stream_url: Camera stream URL (overrides config)
            
        Returns:
            True if initialization successful
        """
        try:
            # Load configuration
            camera_config = self.config.get("camera", {})
            detection_config = self.config.get("detection", {})
            server_config = self.config.get("server", {})
            recording_config = self.config.get("recording", {})
            display_config = self.config.get("display", {})
            
            # Initialize camera
            camera_stream_url = stream_url or camera_config.get("stream_url", get_default_stream_urls()[0])
            self.camera = WiFiCamera(
                camera_stream_url,
                retry_interval=camera_config.get("retry_interval", 5),
                max_retries=camera_config.get("max_retries", 10)
            )
            self.camera.set_error_callback(self._on_camera_error)
            
            # Initialize detector
            self.detector = YOLODetector(
                model_name=detection_config.get("model_name", "yolov8n.pt"),
                confidence_threshold=detection_config.get("confidence_threshold", 0.5),
                iou_threshold=detection_config.get("iou_threshold", 0.45),
                target_classes=detection_config.get("target_classes")
            )
            self.detector.set_frame_skip(detection_config.get("frame_skip", 1))
            
            # Initialize web streamer if enabled
            if server_config.get("enable_web_stream", True):
                self.streamer = VideoStreamer(
                    host=server_config.get("host", "0.0.0.0"),
                    port=server_config.get("port", 5000)
                )
                
            # Initialize video recorder
            self.recorder = VideoRecorder(
                output_dir=recording_config.get("output_dir", "recordings"),
                fps=recording_config.get("fps", 30)
            )
            
            # Setup display window
            if display_config.get("show_display", True):
                cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
                
            logger.info("System initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False
            
    def start(self, stream_url: str = None) -> bool:
        """
        Start the surveillance system
        
        Args:
            stream_url: Camera stream URL
            
        Returns:
            True if system started successfully
        """
        if not self.initialize(stream_url):
            return False
            
        self.is_running = True
        
        # Start camera stream
        if not self.camera.start_stream():
            logger.error("Failed to start camera stream")
            return False
            
        # Start web streamer
        if self.streamer:
            self.streamer.start()
            logger.info(f"Web streamer started at {self.streamer.get_url()}")
            
        # Start main processing loop
        self._processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._processing_thread.start()
        
        logger.info("Drone surveillance system started")
        self._print_controls()
        
        # Run display loop in main thread
        if self.show_display:
            self._display_loop()
        else:
            self._wait_for_shutdown()
            
        return True
        
    def _processing_loop(self):
        """Main processing loop for camera frames"""
        logger.info("Processing loop started")
        
        while self.is_running:
            try:
                # Get frame from camera
                frame = self.camera.get_frame()
                
                if frame is None:
                    time.sleep(0.1)
                    continue
                    
                # Update performance monitor
                self.performance_monitor.update_frame_time()
                
                # Resize frame for processing
                target_size = tuple(self.config.get("display.target_frame_size", (640, 480)))
                processed_frame = FrameProcessor.resize_frame(frame, target_size)
                
                # Run object detection
                start_time = time.time()
                annotated_frame, detections = self.detector.detect(processed_frame)
                detection_time = time.time() - start_time
                
                self.performance_monitor.update_detection_time(detection_time)
                
                # Add information overlay
                if self.config.get("display.show_stats", True):
                    info = self._get_info_overlay(detections, detection_time)
                    annotated_frame = FrameProcessor.add_info_overlay(annotated_frame, info)
                    
                # Update web streamer
                if self.streamer:
                    self.streamer.update_frame(annotated_frame, detections)
                    
                # Save frame if recording
                if self.recorder and self.recorder.is_recording:
                    self.recorder.write_frame(annotated_frame)
                    
                # Store latest frame for display
                self.latest_frame = annotated_frame
                
            except Exception as e:
                logger.error(f"Processing error: {e}")
                time.sleep(0.1)
                
        logger.info("Processing loop stopped")
        
    def _display_loop(self):
        """Display loop for showing video feed"""
        logger.info("Display loop started")
        
        while self.is_running:
            try:
                if hasattr(self, 'latest_frame') and self.latest_frame is not None:
                    cv2.imshow(self.window_name, self.latest_frame)
                    
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                    
                if key == ord('q') or key == 27:  # 'q' or ESC
                    self.stop()
                    break
                elif key == ord(' '):  # Spacebar
                    self._toggle_detection()
                elif key == ord('r'):  # 'r'
                    self._toggle_recording()
                elif key == ord('s'):  # 's'
                    self._save_snapshot()
                elif key == ord('h'):  # 'h'
                    self._print_controls()
                    
            except Exception as e:
                logger.error(f"Display error: {e}")
                time.sleep(0.1)
                
        cv2.destroyAllWindows()
        logger.info("Display loop stopped")
        
    def _wait_for_shutdown(self):
        """Wait for shutdown signal when running without display"""
        while self.is_running:
            time.sleep(1)
            
    def _get_info_overlay(self, detections: list, detection_time: float) -> dict:
        """Get information for overlay display"""
        stats = self.performance_monitor.get_stats()
        camera_fps = self.camera.get_fps() if self.camera else 0
        
        info = {
            "FPS": f"{stats['fps']:.1f}",
            "Camera FPS": f"{camera_fps:.1f}",
            "Detection Time": f"{detection_time*1000:.1f}ms",
            "Objects": len(detections),
            "Runtime": format_time(stats['runtime_seconds'])
        }
        
        # Add detection info
        if detections:
            # Count objects by class
            class_counts = {}
            for detection in detections:
                class_name = detection['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                
            # Add top 3 detected classes
            for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:3]:
                info[f"{class_name}"] = count
                
        # Add recording status
        if self.recorder and self.recorder.is_recording:
            info["● REC"] = ""
            
        # Add streamer status
        if self.streamer and self.streamer.is_streaming:
            stream_stats = self.streamer.stream_stats
            info["STREAM"] = f"{stream_stats['viewers']} viewers"
            
        return info
        
    def _toggle_detection(self):
        """Toggle object detection on/off"""
        if self.detector:
            self.detector.toggle_detection()
            status = "enabled" if self.detector.detection_enabled else "disabled"
            logger.info(f"Detection {status}")
            
    def _toggle_recording(self):
        """Toggle video recording"""
        if self.recorder and hasattr(self, 'latest_frame') and self.latest_frame is not None:
            frame_size = self.latest_frame.shape[1], self.latest_frame.shape[0]
            is_recording = self.recorder.toggle_recording(frame_size)
            status = "started" if is_recording else "stopped"
            logger.info(f"Recording {status}")
            
    def _save_snapshot(self):
        """Save current frame as snapshot"""
        if hasattr(self, 'latest_frame') and self.latest_frame is not None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"snapshot_{timestamp}.jpg"
            cv2.imwrite(filename, self.latest_frame)
            logger.info(f"Snapshot saved: {filename}")
            
    def _on_camera_error(self, error_msg: str):
        """Handle camera error callback"""
        logger.error(f"Camera error: {error_msg}")
        
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
        
    def stop(self):
        """Stop the surveillance system"""
        if not self.is_running:
            return
            
        self.is_running = False
        
        # Stop components
        if self.camera:
            self.camera.stop()
            
        if self.streamer:
            self.streamer.stop()
            
        if self.recorder:
            self.recorder.stop_recording()
            
        logger.info("Drone surveillance system stopped")
        
    def _print_controls(self):
        """Print control instructions"""
        print("\n" + "="*50)
        print("🚁 DRONE SURVEILLANCE SYSTEM CONTROLS")
        print("="*50)
        print("  [SPACE]  Toggle detection ON/OFF")
        print("  [R]      Toggle recording ON/OFF")
        print("  [S]      Save snapshot")
        print("  [H]      Show help (this message)")
        print("  [Q] / [ESC]  Quit application")
        print("="*50)
        
        if self.streamer:
            print(f"🌐 Web Interface: {self.streamer.get_url()}")
            print("="*50)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Drone Surveillance System with YOLO Detection")
    parser.add_argument("--source", "-s", type=str, help="Camera stream URL")
    parser.add_argument("--config", "-c", type=str, default="config.json", help="Configuration file")
    parser.add_argument("--no-display", action="store_true", help="Run without display window")
    parser.add_argument("--list-urls", action="store_true", help="List common camera URLs")
    parser.add_argument("--test-camera", type=str, help="Test camera connection")
    
    args = parser.parse_args()
    
    # Handle special commands
    if args.list_urls:
        print("Common WiFi Camera URLs:")
        for i, url in enumerate(get_default_stream_urls(), 1):
            print(f"  {i}. {url}")
        return
        
    if args.test_camera:
        from camera import test_camera_connection
        print(f"Testing camera connection: {args.test_camera}")
        if test_camera_connection(args.test_camera):
            print("✓ Connection successful")
        else:
            print("✗ Connection failed")
        return
        
    # Create and start surveillance system
    system = DroneSurveillanceSystem(args.config)
    
    if args.no_display:
        system.show_display = False
        
    try:
        success = system.start(args.source)
        if not success:
            logger.error("Failed to start system")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"System error: {e}")
        sys.exit(1)
    finally:
        system.stop()


if __name__ == "__main__":
    main()
