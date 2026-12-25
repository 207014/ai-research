"""OpenCV initialization stub for main.py compatibility."""

def init_opencv():
    """Initialize OpenCV (stub for compatibility)."""
    try:
        import cv2
        return True
    except ImportError:
        return False
