# 🚁 Drone Surveillance System

A complete real-time drone surveillance system with YOLO object detection, WiFi camera streaming, and web interface. Built for performance and reliability.

## 📋 Features

- **📡 WiFi Camera Support**: Connect to ESP32-CAM and other WiFi cameras
- **🎯 Real-time YOLO Detection**: YOLOv8 object detection with configurable models
- **🖥️ Live Display**: Real-time annotated video with bounding boxes and stats
- **🌐 Web Streaming**: Flask-based MJPEG streaming for mobile/web access
- **⚡ Performance Optimized**: Frame skipping, resizing, and threading
- **📹 Video Recording**: Record surveillance footage with timestamps
- **📸 Snapshots**: Save instant screenshots
- **⚙️ Configurable**: JSON-based configuration system
- **🔄 Auto-retry**: Automatic camera reconnection on connection loss

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the System

```bash
# Basic usage with default camera URL
python main.py

# Specify camera URL
python main.py --source http://192.168.4.1/stream

# Run without display (headless mode)
python main.py --no-display

# Test camera connection
python main.py --test-camera http://192.168.4.1/stream

# List common camera URLs
python main.py --list-urls
```

### 3. Access Web Interface

Open your browser and navigate to:
- **Local**: http://localhost:5000
- **Network**: http://YOUR_PC_IP:5000

## 📁 Project Structure

```
drone-surveillance/
├── main.py              # Main application entry point
├── camera.py            # WiFi camera stream handling
├── detector.py          # YOLO object detection
├── server.py            # Flask web streaming
├── utils.py             # Utility functions
├── requirements.txt     # Python dependencies
├── config.json          # Configuration file (auto-generated)
├── recordings/          # Video recordings directory
└── README.md           # This file
```

## 🎮 Controls

When running with display window:

| Key | Function |
|-----|----------|
| **SPACE** | Toggle detection ON/OFF |
| **R** | Toggle video recording |
| **S** | Save snapshot |
| **H** | Show help |
| **Q / ESC** | Quit application |

## 📡 Camera Setup

### Common WiFi Camera URLs

The system automatically tries these common URLs:

1. `http://192.168.4.1/stream` (ESP32-CAM default)
2. `http://192.168.4.1:81/stream` (ESP32-CAM alternative)
3. `http://192.168.0.1:8080/video` (Generic IP camera)
4. `http://192.168.1.1:8080/video` (Alternative IP camera)
5. `rtsp://192.168.4.1:554/stream` (RTSP stream)

### ESP32-CAM Setup

1. Connect to ESP32-CAM WiFi network (SSID: `HF_c387dda5`)
2. Use the default URL: `http://192.168.4.1/stream`
3. Run: `python main.py --source http://192.168.4.1/stream`

### Other IP Cameras

1. Find your camera's IP address
2. Check manufacturer documentation for stream URL
3. Run: `python main.py --source YOUR_CAMERA_URL`

## ⚙️ Configuration

The system uses `config.json` for configuration. Key settings:

```json
{
    "camera": {
        "stream_url": "http://192.168.4.1/stream",
        "retry_interval": 5,
        "max_retries": 10
    },
    "detection": {
        "model_name": "yolov8n.pt",
        "confidence_threshold": 0.5,
        "iou_threshold": 0.45,
        "frame_skip": 1
    },
    "server": {
        "host": "0.0.0.0",
        "port": 5000,
        "enable_web_stream": true
    },
    "display": {
        "target_frame_size": [640, 480],
        "show_stats": true
    }
}
```

### YOLO Models

Available models (from fastest to most accurate):
- `yolov8n.pt` - Nano (fastest, recommended)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large

## 🌐 Web Interface Features

The web interface provides:

- **Live Video Stream**: Real-time MJPEG video feed
- **Performance Stats**: FPS, viewers, runtime
- **Detection Info**: Real-time object detection results
- **Snapshot**: Download current frame
- **Responsive Design**: Works on desktop and mobile

### API Endpoints

- `GET /` - Main web interface
- `GET /video_feed` - MJPEG video stream
- `GET /stats` - Performance statistics (JSON)
- `GET /snapshot` - Download current frame
- `GET /api/detections` - Latest detections (JSON)

## 🔧 Troubleshooting

### Camera Connection Issues

1. **Check WiFi Network**: Ensure you're connected to the same network as the camera
2. **Verify URL**: Test the camera URL in a web browser
3. **Check Firewall**: Make sure port 80/554 isn't blocked
4. **Test Connection**: Use `python main.py --test-camera YOUR_URL`

### Performance Issues

1. **Reduce Resolution**: Decrease `target_frame_size` in config
2. **Increase Frame Skip**: Set `frame_skip` to 2 or 3
3. **Use Smaller Model**: Switch to `yolov8n.pt`
4. **Close Other Apps**: Free up CPU resources

### Detection Issues

1. **Adjust Confidence**: Lower `confidence_threshold` to 0.3
2. **Check Lighting**: Ensure adequate lighting
3. **Verify Model**: Ensure YOLO model downloaded successfully

### Web Streaming Issues

1. **Check Port**: Ensure port 5000 isn't blocked
2. **Firewall**: Allow Python through Windows Firewall
3. **Network Access**: Use `0.0.0.0` host for network access

## 📊 Performance Optimization

### For Real-time Performance (>10 FPS)

1. **Use YOLOv8 Nano**: `model_name: "yolov8n.pt"`
2. **Reduce Resolution**: `target_frame_size: [416, 416]`
3. **Frame Skipping**: `frame_skip: 2`
4. **Confidence Threshold**: `confidence_threshold: 0.6`

### For Higher Accuracy

1. **Use Larger Model**: `model_name: "yolov8s.pt"`
2. **Higher Resolution**: `target_frame_size: [640, 640]`
3. **Lower Threshold**: `confidence_threshold: 0.3`
4. **No Frame Skipping**: `frame_skip: 1`

## 🛠️ Development

### Running Tests

```bash
# Test camera module
python camera.py

# Test detector module
python detector.py

# Test server module
python server.py

# Test utilities
python utils.py
```

### Adding Features

The modular design makes it easy to add new features:

- **Camera Types**: Extend `WiFiCamera` class
- **Detection Models**: Modify `YOLODetector` class
- **Web Features**: Add Flask routes in `server.py`
- **Utilities**: Add functions to `utils.py`

## 📝 Requirements

### System Requirements

- **Python 3.10+**
- **OpenCV 4.8+**
- **4GB+ RAM** (8GB recommended)
- **Dedicated GPU** (optional, for better performance)

### Hardware Requirements

- **WiFi Camera** (ESP32-CAM, IP Camera, etc.)
- **Network Connection** (WiFi or Ethernet)
- **Display** (optional, for headless mode)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

If you encounter issues:

1. Check the troubleshooting section above
2. Verify your camera URL is accessible
3. Ensure all dependencies are installed
4. Check system requirements

For additional support:
- Create an issue on GitHub
- Check the documentation
- Review the code comments

## 🔄 Updates

The system automatically:
- Downloads YOLO models on first run
- Creates configuration file
- Sets up recording directory
- Handles connection failures

## 📈 Monitoring

The system provides comprehensive monitoring:

- **FPS Tracking**: Real-time frames per second
- **Detection Stats**: Processing time and count
- **Camera Status**: Connection health
- **Web Stats**: Viewer count and bandwidth
- **System Resources**: Memory and CPU usage

---

**Built with ❤️ for drone surveillance and security applications**
