import cv2
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from PIL import Image
import numpy as np

def extract_frames_from_video_bytes(video_path, min_scene_len=2):
    # use PySceneDetect to detect scenes and take middle frame of each scene
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=30.0))
    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    scene_list = scene_manager.get_scene_list()
    frames = []
    cap = cv2.VideoCapture(video_path)
    for scene in scene_list:
        start_f = scene[0].get_frames()
        end_f = scene[1].get_frames()
        mid = (start_f + end_f) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, frame = cap.read()
        if ret:
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append((mid, pil))
    cap.release()
    return frames

def extract_frames_by_interval(video_path, interval_sec=2):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = int(fps * interval_sec)
    frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % step == 0:
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append((i, pil))
        i += 1
    cap.release()
    return frames
