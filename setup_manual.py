"""
Manual setup script to download YOLO model and test system components
"""

import os
import sys
import urllib.request
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_yolo_model(model_name="yolov8n.pt"):
    """
    Download YOLO model manually
    
    Args:
        model_name: Name of the model to download
    """
    try:
        # Try using ultralytics to download
        from ultralytics import YOLO
        
        logger.info(f"Attempting to download {model_name} using ultralytics...")
        model = YOLO(model_name)
        logger.info(f"✓ Successfully loaded {model_name}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download model using ultralytics: {e}")
        
        # Try manual download
        try:
            base_url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
            model_url = base_url + model_name
            
            logger.info(f"Attempting manual download from {model_url}...")
            
            # Download the model
            urllib.request.urlretrieve(model_url, model_name)
            logger.info(f"✓ Successfully downloaded {model_name}")
            return True
            
        except Exception as e2:
            logger.error(f"Manual download also failed: {e2}")
            return False


def test_yolo_import():
    """Test YOLO import and basic functionality"""
    try:
        from ultralytics import YOLO
        logger.info("✓ Ultralytics YOLO import successful")
        
        # Test with a small dummy image
        import numpy as np
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        
        # Try to load model (will download if not present)
        model = YOLO("yolov8n.pt")
        logger.info("✓ YOLO model loaded successfully")
        
        # Test inference
        results = model(dummy_image, verbose=False)
        logger.info(f"✓ YOLO inference test successful - detected {len(results)} results")
        
        return True
        
    except Exception as e:
        logger.error(f"YOLO test failed: {e}")
        return False


def test_camera_connection():
    """Test camera connection with common URLs"""
    import cv2
    
    urls = [
        "http://192.168.4.1/stream",
        "http://192.168.4.1:81/stream", 
        "http://192.168.0.1:8080/video",
        "http://localhost:8080/video",
        "0"  # Test with local webcam
    ]
    
    for url in urls:
        try:
            logger.info(f"Testing camera URL: {url}")
            cap = cv2.VideoCapture(url)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    logger.info(f"✓ Successfully connected to {url}")
                    logger.info(f"  Frame size: {frame.shape}")
                    cap.release()
                    return url
                    
            cap.release()
            
        except Exception as e:
            logger.warning(f"Failed to connect to {url}: {e}")
            
    return None


def create_test_video():
    """Create a test video file for demonstration"""
    import cv2
    import numpy as np
    
    # Create a test video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('test_video.mp4', fourcc, 20.0, (640, 480))
    
    for i in range(100):
        # Create a frame with moving object
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add a moving rectangle
        x = int(320 + 200 * np.sin(i * 0.1))
        y = int(240 + 100 * np.cos(i * 0.1))
        cv2.rectangle(frame, (x-50, y-50), (x+50, y+50), (0, 255, 0), -1)
        
        # Add text
        cv2.putText(frame, f"Frame {i}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    logger.info("✓ Test video created: test_video.mp4")
    return "test_video.mp4"


def main():
    """Main setup function"""
    print("="*60)
    print("🚁 DRONE SURVEILLANCE SYSTEM - MANUAL SETUP")
    print("="*60)
    
    # Test Python environment
    print("\n1. Testing Python environment...")
    print(f"   Python version: {sys.version}")
    
    # Test imports
    print("\n2. Testing required imports...")
    
    try:
        import cv2
        print("   ✓ OpenCV imported successfully")
    except ImportError as e:
        print(f"   ✗ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("   ✓ NumPy imported successfully")
    except ImportError as e:
        print(f"   ✗ NumPy import failed: {e}")
        return False
    
    try:
        import flask
        print("   ✓ Flask imported successfully")
    except ImportError as e:
        print(f"   ✗ Flask import failed: {e}")
        return False
    
    # Test YOLO
    print("\n3. Testing YOLO model...")
    if not test_yolo_import():
        print("   ✗ YOLO test failed - trying manual download...")
        
        if download_yolo_model():
            print("   ✓ Manual download successful")
        else:
            print("   ✗ Manual download failed - please check internet connection")
            print("   You can also try running this in Python:")
            print("   >>> from ultralytics import YOLO")
            print("   >>> model = YOLO('yolov8n.pt')")
            return False
    
    # Test camera
    print("\n4. Testing camera connections...")
    working_url = test_camera_connection()
    
    if working_url:
        print(f"   ✓ Found working camera: {working_url}")
    else:
        print("   ⚠ No camera found - you can still test with webcam or video file")
        print("   Try running: python main.py --source 0")
        print("   Or create a test video: python setup_manual.py --create-test-video")
    
    # Create directories
    print("\n5. Creating necessary directories...")
    directories = ["recordings", "logs"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"   ✓ Directory created: {directory}")
    
    print("\n" + "="*60)
    print("✓ SETUP COMPLETE!")
    print("="*60)
    
    if working_url:
        print(f"\n🚀 RUN COMMAND:")
        print(f"python main.py --source {working_url}")
    else:
        print("\n🚀 RUN COMMANDS:")
        print("python main.py --source 0                    # Use webcam")
        print("python main.py --source test_video.mp4       # Use test video")
        print("python main.py --source YOUR_CAMERA_URL      # Use your camera")
    
    print("\n🌐 WEB INTERFACE:")
    print("After starting, open: http://localhost:5000")
    
    print("\n📋 CONTROLS:")
    print("SPACE - Toggle detection")
    print("R     - Toggle recording") 
    print("S     - Save snapshot")
    print("Q     - Quit")
    
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Manual setup for drone surveillance system")
    parser.add_argument("--create-test-video", action="store_true", help="Create test video")
    parser.add_argument("--download-model", type=str, default="yolov8n.pt", help="Download specific YOLO model")
    
    args = parser.parse_args()
    
    if args.create_test_video:
        create_test_video()
    elif args.download_model:
        download_yolo_model(args.download_model)
    else:
        main()
