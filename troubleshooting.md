# 🔧 Troubleshooting Guide

## Common Issues and Solutions

### 1. YOLO Model Download Failed

**Problem**: `Download failure for https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt`

**Solutions**:
```bash
# Run the manual setup script
python setup_manual.py

# Or download manually in Python
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Check internet connection and try again
```

### 2. Camera Connection Failed

**Problem**: `Connection to tcp://192.168.4.1:80 failed`

**Solutions**:
```bash
# Test camera connection
python main.py --test-camera http://192.168.4.1/stream

# Try alternative URLs
python main.py --source http://192.168.4.1:81/stream
python main.py --source http://192.168.0.1:8080/video

# Use webcam for testing
python main.py --source 0

# List all available camera URLs
python main.py --list-urls
```

### 3. ESP32-CAM Setup

**Steps to connect ESP32-CAM**:

1. **Connect to WiFi**:
   - WiFi SSID: `HF_c387dda5`
   - Check ESP32-CAM manual for password

2. **Find Camera IP**:
   - Usually `192.168.4.1`
   - Can be `192.168.0.1` or `192.168.1.1`

3. **Test Connection**:
   ```bash
   # Open in browser
   http://192.168.4.1/stream
   
   # Test with system
   python main.py --test-camera http://192.168.4.1/stream
   ```

4. **Common ESP32-CAM URLs**:
   - `http://192.168.4.1/stream` (most common)
   - `http://192.168.4.1:81/stream` (alternative port)
   - `http://192.168.4.1/capture` (single image)

### 4. Video File Issues

**Problem**: Video file reading fails

**Solutions**:
```bash
# Create test video
python setup_manual.py --create-test-video

# Use webcam instead
python main.py --source 0

# Use different video format
# Convert video to MP4 with H.264 codec
```

### 5. Web Server Issues

**Problem**: Cannot access web interface

**Solutions**:
```bash
# Check if server is running
# Look for: "Web server started at http://0.0.0.0:5000"

# Try different URLs in browser:
http://localhost:5000
http://127.0.0.1:5000
http://YOUR_PC_IP:5000

# Check Windows Firewall
# Allow Python through Windows Firewall

# Check port availability
netstat -an | findstr :5000
```

### 6. Performance Issues

**Problem**: Low FPS or lag

**Solutions**:

1. **Reduce Resolution** (edit `config.json`):
```json
{
    "display": {
        "target_frame_size": [416, 416]
    }
}
```

2. **Increase Frame Skip**:
```json
{
    "detection": {
        "frame_skip": 2
    }
}
```

3. **Use Smaller Model**:
```json
{
    "detection": {
        "model_name": "yolov8n.pt"
    }
}
```

4. **Adjust Confidence Threshold**:
```json
{
    "detection": {
        "confidence_threshold": 0.6
    }
}
```

### 7. Python Environment Issues

**Problem**: Import errors or missing packages

**Solutions**:
```bash
# Reinstall all packages
pip install -r requirements.txt --force-reinstall

# Check Python version (requires 3.10+)
python --version

# Check OpenCV installation
python -c "import cv2; print(cv2.__version__)"

# Check YOLO installation
python -c "from ultralytics import YOLO; print('YOLO OK')"
```

### 8. Windows Specific Issues

**Problem**: PowerShell command issues

**Solutions**:
```powershell
# Use semicolon instead of &&
cd "e:/Niyaz/DRONE CAMERA"; python main.py

# Or run separately
cd "e:/Niyaz/DRONE CAMERA"
python main.py
```

### 9. Testing Without Camera

**If you don't have a WiFi camera yet**:

```bash
# Test with webcam
python main.py --source 0

# Test with demo
python demo.py --detection

# Test web streaming demo
python demo.py --web

# Run component tests
python test_system.py
```

### 10. Getting Help

**Debug Mode**:
```bash
# Enable debug logging
python main.py --config config.json

# Check logs in terminal output
```

**System Information**:
```bash
# Check your IP address
ipconfig

# Check camera network
ping 192.168.4.1

# Check port usage
netstat -an | findstr :80
```

## Quick Start Checklist

1. ✅ **Install Dependencies**: `pip install -r requirements.txt`
2. ✅ **Download YOLO Model**: `python setup_manual.py`
3. ✅ **Test Components**: `python test_system.py`
4. ✅ **Connect Camera**: Find your camera URL
5. ✅ **Test Connection**: `python main.py --test-camera YOUR_URL`
6. ✅ **Run System**: `python main.py --source YOUR_URL`
7. ✅ **Open Web Interface**: `http://localhost:5000`

## Emergency Commands

```bash
# Reset everything
rm config.json recordings/* *.jpg 2>nul
python setup_manual.py

# Test basic functionality
python test_system.py

# Run demo
python demo.py --detection
```

## Contact & Support

If issues persist:

1. Check all error messages in terminal
2. Verify camera is powered and connected
3. Ensure same WiFi network as camera
4. Try different camera URLs
5. Test with webcam first

The system is designed to be robust and should work with most IP cameras and webcams.
