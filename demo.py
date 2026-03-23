"""
Simple demo to test the drone surveillance system components
"""

import cv2
import numpy as np
import time
from detector import YOLODetector
from utils import FrameProcessor, PerformanceMonitor
import threading


def create_demo_frame(width=640, height=480):
    """Create a demo frame with moving objects"""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add background
    frame[:] = (50, 50, 50)  # Dark gray background
    
    # Add moving rectangles (simulating detected objects)
    current_time = time.time()
    
    # Moving car
    car_x = int(width/2 + 150 * np.sin(current_time * 0.5))
    car_y = int(height/2 + 50 * np.cos(current_time * 0.3))
    cv2.rectangle(frame, (car_x-40, car_y-20), (car_x+40, car_y+20), (0, 255, 0), -1)
    cv2.putText(frame, "CAR", (car_x-20, car_y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    # Moving person
    person_x = int(width/2 + 100 * np.sin(current_time * 0.7))
    person_y = int(height/2 + 100 * np.cos(current_time * 0.4))
    cv2.circle(frame, (person_x, person_y), 15, (255, 0, 0), -1)
    cv2.putText(frame, "PERSON", (person_x-30, person_y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Add timestamp
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, timestamp, (10, height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame


def demo_detection():
    """Demo YOLO detection with synthetic frames"""
    print("🚁 DRONE SURVEILLANCE SYSTEM - DEMO MODE")
    print("="*50)
    
    # Initialize detector
    try:
        detector = YOLODetector()
        print("✓ YOLO detector initialized")
    except Exception as e:
        print(f"✗ Failed to initialize detector: {e}")
        return
    
    # Initialize performance monitor
    monitor = PerformanceMonitor()
    print("✓ Performance monitor initialized")
    
    # Create window
    window_name = "Drone Surveillance Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    
    print("\n📋 CONTROLS:")
    print("SPACE - Toggle detection")
    print("R     - Reset stats")
    print("Q     - Quit")
    print("\n🎬 Starting demo...")
    
    frame_count = 0
    detection_enabled = True
    
    while True:
        try:
            # Create demo frame
            frame = create_demo_frame()
            frame_count += 1
            
            # Update performance monitor
            monitor.update_frame_time()
            
            # Run detection
            if detection_enabled:
                start_time = time.time()
                annotated_frame, detections = detector.detect(frame)
                detection_time = time.time() - start_time
                monitor.update_detection_time(detection_time)
            else:
                annotated_frame = frame.copy()
                detections = []
                detection_time = 0
            
            # Add info overlay
            stats = monitor.get_stats()
            info = {
                "FPS": f"{stats['fps']:.1f}",
                "Frame": frame_count,
                "Detection": "ON" if detection_enabled else "OFF",
                "Objects": len(detections),
                "Detection Time": f"{detection_time*1000:.1f}ms",
                "Runtime": f"{int(stats['runtime_seconds'])}s"
            }
            
            annotated_frame = FrameProcessor.add_info_overlay(annotated_frame, info, (10, 30))
            
            # Show frame
            cv2.imshow(window_name, annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord(' '):  # Space
                detection_enabled = not detection_enabled
                status = "enabled" if detection_enabled else "disabled"
                print(f"Detection {status}")
            elif key == ord('r'):  # R
                monitor.reset()
                print("Stats reset")
                
        except Exception as e:
            print(f"Error in demo loop: {e}")
            break
    
    # Cleanup
    cv2.destroyAllWindows()
    final_stats = monitor.get_stats()
    print("\n📊 FINAL STATISTICS:")
    print(f"Total Frames: {final_stats['total_frames']}")
    print(f"Average FPS: {final_stats['fps']:.1f}")
    print(f"Runtime: {final_stats['runtime_seconds']:.1f}s")
    print("Demo completed!")


def demo_web_stream():
    """Demo web streaming without camera"""
    print("🌐 WEB STREAMING DEMO")
    print("="*30)
    
    try:
        from server import VideoStreamer
        
        # Create streamer
        streamer = VideoStreamer()
        print("✓ Video streamer created")
        
        # Start server
        streamer.start()
        print(f"✓ Web server started at {streamer.get_url()}")
        
        # Generate demo frames
        frame_count = 0
        start_time = time.time()
        
        print("\n🎬 Generating demo frames...")
        print("🌐 Open browser and go to: http://localhost:5000")
        print("Press Ctrl+C to stop")
        
        try:
            while True:
                frame = create_demo_frame()
                frame_count += 1
                
                # Add frame counter
                cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Update streamer
                detections = [{'class_name': 'demo_object', 'confidence': 0.9}]
                streamer.update_frame(frame, detections)
                
                time.sleep(1/30)  # 30 FPS
                
        except KeyboardInterrupt:
            print("\nStopping demo...")
            
        finally:
            streamer.stop()
            print("✓ Web server stopped")
            
    except Exception as e:
        print(f"✗ Web streaming demo failed: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Drone surveillance system demo")
    parser.add_argument("--web", action="store_true", help="Run web streaming demo")
    parser.add_argument("--detection", action="store_true", help="Run detection demo")
    
    args = parser.parse_args()
    
    if args.web:
        demo_web_stream()
    elif args.detection or len(args) == 1:  # Default to detection demo
        demo_detection()
    else:
        print("Use --detection for detection demo or --web for web streaming demo")
