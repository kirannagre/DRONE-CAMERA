"""
YOLO Object Detection Module
Uses Ultralytics YOLOv8 for real-time object detection
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import logging
from typing import List, Tuple, Dict, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLODetector:
    """
    YOLOv8 Object Detector with performance optimization
    """
    
    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5, 
                 iou_threshold: float = 0.45, target_classes: Optional[List[str]] = None):
        """
        Initialize YOLO detector
        
        Args:
            model_name: YOLO model name (yolov8n.pt, yolov8s.pt, etc.)
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            target_classes: List of classes to detect (None for all)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.target_classes = target_classes
        self.model = None
        self.class_names = []
        self.detection_enabled = True
        self.frame_skip = 1  # Process every frame
        self.frame_counter = 0
        self.inference_time = 0
        self.total_detections = 0
        
        # Performance metrics
        self.fps = 0
        self.last_fps_time = time.time()
        self.fps_frame_count = 0
        
        self._load_model()
        
    def _load_model(self):
        """Load YOLO model"""
        try:
            logger.info(f"Loading YOLO model: {self.model_name}")
            self.model = YOLO(self.model_name)
            self.class_names = self.model.names
            logger.info(f"Model loaded successfully. Classes: {len(self.class_names)}")
            
            if self.target_classes:
                # Filter target classes
                valid_classes = []
                for class_name in self.target_classes:
                    if class_name in self.class_names.values():
                        valid_classes.append(class_name)
                    else:
                        logger.warning(f"Class '{class_name}' not found in model")
                self.target_classes = valid_classes
                logger.info(f"Target classes: {self.target_classes}")
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
            
    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Perform object detection on frame
        
        Args:
            frame: Input image frame
            
        Returns:
            Tuple of (annotated_frame, detections)
            detections: List of dictionaries with detection info
        """
        if not self.detection_enabled:
            return frame, []
            
        self.frame_counter += 1
        
        # Skip frames for performance
        if self.frame_counter % self.frame_skip != 0:
            return frame, []
            
        start_time = time.time()
        
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            # Process results
            detections = []
            annotated_frame = frame.copy()
            
            if results and len(results) > 0:
                result = results[0]
                
                # Extract detections
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = map(int, boxes[i])
                        confidence = float(confidences[i])
                        class_id = class_ids[i]
                        class_name = self.class_names[class_id]
                        
                        # Filter by target classes if specified
                        if self.target_classes and class_name not in self.target_classes:
                            continue
                            
                        detection = {
                            'bbox': (x1, y1, x2, y2),
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name
                        }
                        detections.append(detection)
                        
                        # Draw detection on frame
                        self._draw_detection(annotated_frame, detection)
                        
            self.inference_time = time.time() - start_time
            self.total_detections += len(detections)
            
            # Update FPS
            self._update_fps()
            
            return annotated_frame, detections
            
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return frame, []
            
    def _draw_detection(self, frame: np.ndarray, detection: Dict):
        """
        Draw detection bounding box and label on frame
        
        Args:
            frame: Input frame
            detection: Detection dictionary
        """
        x1, y1, x2, y2 = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Choose color based on class
        color = self._get_class_color(detection['class_id'])
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label
        label = f"{class_name}: {confidence:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        # Draw label background
        cv2.rectangle(
            frame,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )
        
    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        """
        Get color for specific class ID
        
        Args:
            class_id: Class ID
            
        Returns:
            Tuple of (B, G, R) color values
        """
        # Generate consistent colors for each class
        colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
            (0, 128, 128),  # Teal
            (128, 128, 0),  # Olive
        ]
        
        return colors[class_id % len(colors)]
        
    def _update_fps(self):
        """Update FPS counter"""
        self.fps_frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.fps_frame_count / (current_time - self.last_fps_time)
            self.fps_frame_count = 0
            self.last_fps_time = current_time
            
    def toggle_detection(self):
        """Toggle detection on/off"""
        self.detection_enabled = not self.detection_enabled
        status = "enabled" if self.detection_enabled else "disabled"
        logger.info(f"Detection {status}")
        
    def set_confidence_threshold(self, threshold: float):
        """Set confidence threshold for detections"""
        self.confidence_threshold = max(0.1, min(1.0, threshold))
        logger.info(f"Confidence threshold set to {self.confidence_threshold}")
        
    def set_frame_skip(self, frame_skip: int):
        """Set frame skip for performance optimization"""
        self.frame_skip = max(1, frame_skip)
        logger.info(f"Frame skip set to {self.frame_skip}")
        
    def get_performance_stats(self) -> Dict:
        """
        Get performance statistics
        
        Returns:
            Dict with performance metrics
        """
        return {
            'fps': self.fps,
            'inference_time': self.inference_time,
            'total_detections': self.total_detections,
            'detection_enabled': self.detection_enabled,
            'frame_skip': self.frame_skip,
            'confidence_threshold': self.confidence_threshold
        }
        
    def reset_stats(self):
        """Reset performance statistics"""
        self.total_detections = 0
        self.fps = 0
        self.fps_frame_count = 0
        self.last_fps_time = time.time()


def get_available_models() -> List[str]:
    """
    Get list of available YOLO models
    
    Returns:
        List of available model names
    """
    return [
        "yolov8n.pt",  # Nano - fastest
        "yolov8s.pt",  # Small
        "yolov8m.pt",  # Medium
        "yolov8l.pt",  # Large
        "yolov8x.pt",  # Extra Large
    ]


def get_common_classes() -> List[str]:
    """
    Get list of commonly detected classes for drone surveillance
    
    Returns:
        List of common class names
    """
    return [
        'person',
        'car',
        'truck',
        'bus',
        'motorcycle',
        'bicycle',
        'dog',
        'cat',
        'chair',
        'table',
        'cell phone',
        'laptop',
        'tv',
        'book',
        'bottle'
    ]


if __name__ == "__main__":
    # Test detector
    print("Testing YOLO Detector...")
    
    try:
        detector = YOLODetector()
        print(f"✓ Detector initialized with model: {detector.model_name}")
        print(f"✓ Available classes: {len(detector.class_names)}")
        print(f"✓ Performance stats: {detector.get_performance_stats()}")
        
        # Test with dummy image
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated_frame, detections = detector.detect(test_frame)
        
        print(f"✓ Detection test completed")
        print(f"✓ Detections found: {len(detections)}")
        
    except Exception as e:
        print(f"✗ Detector test failed: {e}")
