"""
Yaşlı Düşme Algılama - CNN-LSTM Ana Program
Eğitilmiş LSTM modelini kullanarak canlı kamera veya video üzerinde tespit yapar.

Kullanım:
    # Canlı kamera
    python main.py

    # Video dosyası test
    python main.py --video ../data/falls/test.mp4

    # JSON log ile
    python main.py --video test.mp4 --log-json results.json

    # TorchScript model ile (daha hızlı inference)
    python main.py --torchscript
"""

import sys
import os
import io
import json
import time
import logging
import argparse
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from pose_detector import PoseDetector
from inference import LSTMFallDetector, FallState
from alert_system import AlertSystem


# Renkler
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_BLUE = (255, 100, 0)

STATE_COLORS = {
    FallState.UNKNOWN: COLOR_WHITE,
    FallState.ANALYZING: COLOR_BLUE,
    FallState.NORMAL: COLOR_GREEN,
    FallState.FALL: COLOR_RED,
}


def setup_logging(config: dict):
    log_file = config.get("log_file", "logs/cnn_lstm.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config.get("log_level", "INFO")),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger("CNNLSTM")


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def draw_overlay(frame, state, probability, debug_info, fps, display_cfg):
    """Frame üzerine durum overlay'i çiz."""
    h, w = frame.shape[:2]

    color = STATE_COLORS.get(state, COLOR_WHITE)
    cv2.rectangle(frame, (0, 0), (w, 70), COLOR_BLACK, -1)
    cv2.rectangle(frame, (0, 0), (w, 70), color, 3)

    # Durum
    state_text = f"{state.value}"
    cv2.putText(frame, state_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Olasılık
    if display_cfg.get("show_probability", True):
        prob_text = f"Olasilik: {probability:.1%}"
        cv2.putText(frame, prob_text, (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # FPS
    if display_cfg.get("show_fps", True):
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 2)

    # Buffer durumu
    if debug_info:
        buffer_text = f"Buffer: {debug_info.get('buffer_fill', 0)}/{20}"
        cv2.putText(frame, buffer_text, (w - 150, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

        # Vote ratio
        vote = debug_info.get("vote_ratio", 0)
        if vote > 0:
            cv2.putText(frame, f"Vote: {vote:.1%}", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

    # Fall alarm overlay
    if state == FallState.FALL:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), COLOR_RED, 8)
        text = "DUSME!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 2.5
        thickness = 5
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(frame, text, ((w - tw)//2, (h + th)//2),
                    font, scale, COLOR_RED, thickness)

    return frame


def run_video(video_path: str, config: dict, model_path: str,
              scaler_path: str, logger,
              output_log: str = None):
    """Video dosyası üzerinde inference."""
    inf_cfg = config["inference"]
    pose_cfg = config["pose_detection"]
    data_cfg = config["data"]
    display_cfg = config["display"]

    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices")
    )

    detector = LSTMFallDetector(
        model_path=model_path,
        scaler_path=scaler_path,
        sequence_length=data_cfg["sequence_length"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        vote_window=inf_cfg["vote_window"],
        vote_threshold=inf_cfg["vote_threshold"],
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Video açılamadı: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video: {video_path} ({total_frames} frame)")

    fall_count = 0
    frame_idx = 0
    frame_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pose + feature
        landmarks, results = pose_detector.process_frame(frame)
        feature_vec = pose_detector.extract_feature_vector(landmarks)

        # Frame'i çiz
        if display_cfg.get("show_landmarks", True):
            frame = pose_detector.draw_landmarks(frame, results)

        # LSTM tahmin
        state, probability, debug_info = detector.process_feature(feature_vec)

        # JSON log
        if output_log:
            frame_results.append({
                "frame": frame_idx,
                "state": state.value,
                "probability": round(probability, 4),
                "vote_ratio": round(debug_info.get("vote_ratio", 0), 4),
                "has_pose": landmarks is not None
            })

        if state == FallState.FALL:
            fall_count += 1

        # Overlay
        frame = draw_overlay(frame, state, probability, debug_info, 0, display_cfg)

        if display_cfg.get("show_video", True):
            cv2.imshow("Fall Detection - CNN-LSTM", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    pose_detector.close()

    logger.info(f"\nÖzet: {fall_count}/{frame_idx} frame'de düşme algılandı")

    if output_log:
        summary = {
            "mode": "video",
            "source": video_path,
            "model": model_path,
            "total_frames": frame_idx,
            "fall_frames": fall_count,
            "fall_ratio": fall_count / max(frame_idx, 1),
            "config": inf_cfg,
            "frames": frame_results
        }
        with open(output_log, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"📊 Sonuçlar: {output_log}")


def run_camera(config: dict, model_path: str, scaler_path: str,
                logger,
                output_log: str = None, max_seconds: int = 0):
    """Canlı kamera modu."""
    cam_cfg = config["camera"]
    inf_cfg = config["inference"]
    pose_cfg = config["pose_detection"]
    data_cfg = config["data"]
    alert_cfg = config["alert"]
    display_cfg = config["display"]

    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices")
    )

    detector = LSTMFallDetector(
        model_path=model_path,
        scaler_path=scaler_path,
        sequence_length=data_cfg["sequence_length"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        vote_window=inf_cfg["vote_window"],
        vote_threshold=inf_cfg["vote_threshold"],
    )

    alert_system = AlertSystem(alert_cfg)

    cap = cv2.VideoCapture(cam_cfg["id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    cap.set(cv2.CAP_PROP_FPS, cam_cfg["fps"])

    if not cap.isOpened():
        logger.error("Kamera açılamadı!")
        return

    logger.info("✅ CNN-LSTM sistem hazır. Çıkış: 'q'")

    fps_buffer = []
    last_time = time.time()
    frame_results = []
    fall_count = 0
    frame_idx = 0
    session_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            now = time.time()
            dt = now - last_time
            last_time = now
            fps = 1.0 / dt if dt > 0 else 0
            fps_buffer.append(fps)
            if len(fps_buffer) > 30:
                fps_buffer.pop(0)
            avg_fps = sum(fps_buffer) / len(fps_buffer)

            landmarks, results = pose_detector.process_frame(frame)
            feature_vec = pose_detector.extract_feature_vector(landmarks)

            if display_cfg.get("show_landmarks", True):
                frame = pose_detector.draw_landmarks(frame, results)

            state, probability, debug_info = detector.process_feature(feature_vec)

            if output_log:
                frame_results.append({
                    "frame": frame_idx,
                    "timestamp": round(time.time() - session_start, 3),
                    "state": state.value,
                    "probability": round(probability, 4),
                    "vote_ratio": round(debug_info.get("vote_ratio", 0), 4),
                    "has_pose": landmarks is not None
                })

            if state == FallState.FALL:
                fall_count += 1
                if detector.is_alert_state(state):
                    alert_system.trigger_alert(frame, probability, debug_info)

            frame = draw_overlay(frame, state, probability, debug_info, avg_fps, display_cfg)

            if display_cfg.get("show_video", True):
                cv2.imshow("Fall Detection - CNN-LSTM", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    detector.reset()
                    logger.info("Detector reset")
                elif key == ord('s'):
                    alert_system.save_screenshot(frame)

            frame_idx += 1

            if max_seconds > 0 and (time.time() - session_start) >= max_seconds:
                logger.info(f"Max süre ({max_seconds}s) doldu")
                break

    except KeyboardInterrupt:
        logger.info("Kullanıcı durdurdu")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()
        alert_system.cleanup()

        if output_log:
            summary = {
                "mode": "camera",
                "source": f"camera_id={cam_cfg['id']}",
                "model": model_path,
                "total_frames": frame_idx,
                "fall_frames": fall_count,
                "fall_ratio": fall_count / max(frame_idx, 1),
                "duration_seconds": time.time() - session_start,
                "config": inf_cfg,
                "frames": frame_results
            }
            with open(output_log, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            logger.info(f"📊 Sonuçlar: {output_log}")

        logger.info("Sistem kapatıldı")


def main():
    parser = argparse.ArgumentParser(description="CNN-LSTM Fall Detection")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--video", default=None, help="Video dosyası (yoksa kamera)")
    parser.add_argument("--model", default=None,
                        help="Model yolu (varsayılan config'den)")
    parser.add_argument("--scaler", default=None,
                        help="Scaler yolu (varsayılan config'den)")
    parser.add_argument("--torchscript", action="store_true",
                        help="TorchScript model kullan (.torchscript dosyası)")
    parser.add_argument("--log-json", default=None)
    parser.add_argument("--max-seconds", type=int, default=0)
    args = parser.parse_args()

    # Çalışma dizini → proje kökü
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    os.chdir(project_root)

    config = load_config(args.config)
    logger = setup_logging(config["logging"])

    logger.info("=" * 60)
    logger.info("CNN-LSTM Yaşlı Düşme Algılama Sistemi")
    logger.info("=" * 60)

    # Model path belirle
    inf_cfg = config["inference"]
    if args.model:
        model_path = args.model
    elif args.torchscript:
        model_path = inf_cfg.get("torchscript_model_path", "models/best_model.torchscript")
    else:
        model_path = inf_cfg["model_path"]

    scaler_path = args.scaler or inf_cfg["scaler_path"]

    # Modeller var mı?
    if not Path(model_path).exists():
        logger.error(f"Model bulunamadı: {model_path}")
        logger.error("Önce eğitim yapın: python train.py")
        return 1
    if not Path(scaler_path).exists():
        logger.error(f"Scaler bulunamadı: {scaler_path}")
        return 1

    logger.info(f"Model: {model_path}")
    logger.info(f"Scaler: {scaler_path}")

    if args.video:
        run_video(args.video, config, model_path, scaler_path,
                   logger, args.log_json)
    else:
        run_camera(config, model_path, scaler_path,
                    logger, args.log_json, args.max_seconds)

    return 0


if __name__ == "__main__":
    sys.exit(main())
