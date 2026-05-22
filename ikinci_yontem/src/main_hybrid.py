"""
Hybrid Yaşlı Düşme Algılama — Production Sistemi (BlazePose + LSTM Ensemble)

Bu modül iki algılama yöntemini birleştirir:
- LSTM (deep learning): zamansal pattern
- BlazePose (rule-based): açı/postür kuralları + safe region + onay penceresi

Karar mantığı (Hybrid LOOSE — held-out testte %100 recall):
- Her iki sistem de FALL → CONFIRMED_FALL (alarm + kayıt)
- Tek sistem FALL        → WARNING (overlay'de göster, opsiyonel log)
- Hiçbiri               → NORMAL

Kullanım:
    # Canlı kamera (varsayılan)
    python main_hybrid.py

    # Video dosyası
    python main_hybrid.py --video ../data/heldout/falls/subject4_05.mp4

    # Sadece WARNING durumlarını da alarm kabul et (loose mode)
    python main_hybrid.py --mode loose

Kontroller (pencere açıkken):
    q  çıkış
    r  detector reset
    s  ekran görüntüsü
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
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from pose_detector import PoseDetector
from inference import LSTMFallDetector
from hybrid_detector import HybridFallDetector, HybridState
from alert_system import AlertSystem


# Renkler
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_ORANGE = (0, 165, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_GRAY = (128, 128, 128)
COLOR_CYAN = (255, 255, 0)

STATE_COLORS = {
    HybridState.UNKNOWN: COLOR_GRAY,
    HybridState.NORMAL: COLOR_GREEN,
    HybridState.WARNING: COLOR_ORANGE,
    HybridState.CONFIRMED_FALL: COLOR_RED,
}


def setup_logging(config: dict):
    log_file = config.get("log_file", "logs/hybrid.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config.get("log_level", "INFO")),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger("Hybrid")


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def draw_safe_regions(frame, regions, h, w):
    """Yatak/sandalye bölgelerini çiz."""
    for region in regions:
        x1 = int(region.get("x1", 0) * w)
        y1 = int(region.get("y1", 0) * h)
        x2 = int(region.get("x2", 1) * w)
        y2 = int(region.get("y2", 1) * h)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_CYAN, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_CYAN, 2)
        cv2.putText(frame, region.get("name", "safe"), (x1 + 5, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1)
    return frame


def draw_overlay(frame, state, score, debug, fps):
    """Frame'e durum overlay'i çiz."""
    h, w = frame.shape[:2]
    color = STATE_COLORS.get(state, COLOR_WHITE)

    cv2.rectangle(frame, (0, 0), (w, 80), COLOR_BLACK, -1)
    cv2.rectangle(frame, (0, 0), (w, 80), color, 3)

    # Durum + skor
    state_text = f"{state.value} ({score:.0%})"
    cv2.putText(frame, state_text, (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # LSTM vs BlazePose ayrı göstergeler
    lstm_state = debug.get("lstm_state", "?")
    blaze_state = debug.get("blaze_state", "?")
    sub = f"LSTM: {lstm_state} ({debug.get('lstm_prob', 0):.0%})  |  BLAZE: {blaze_state}"
    cv2.putText(frame, sub, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 2)

    # CONFIRMED alarm overlay
    if state == HybridState.CONFIRMED_FALL:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), COLOR_RED, 8)
        text = "DUSME ALARMI!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 2.0
        thickness = 5
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(frame, text, ((w - tw)//2, (h + th)//2),
                    font, scale, COLOR_RED, thickness)

    return frame


def init_systems(config_lstm: dict, config_blaze: dict, logger):
    """LSTM + Hybrid başlat."""
    inf_cfg = config_lstm["inference"]
    data_cfg = config_lstm["data"]
    pose_cfg = config_lstm["pose_detection"]

    src_dir = Path(__file__).resolve().parent
    model_path = src_dir.parent / inf_cfg["model_path"]
    scaler_path = src_dir.parent / inf_cfg["scaler_path"]

    if not model_path.exists():
        logger.error(f"Model yok: {model_path}")
        logger.error("Önce eğitim yapın: python train.py")
        return None

    pose = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"],
        landmark_indices=data_cfg.get("use_landmarks_indices"),
    )

    lstm = LSTMFallDetector(
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        sequence_length=data_cfg["sequence_length"],
        confidence_threshold=inf_cfg["confidence_threshold"],
        vote_window=inf_cfg["vote_window"],
        vote_threshold=inf_cfg["vote_threshold"],
        confirmation_seconds=0.0,  # hybrid'de BlazePose'un onayı yeterli
    )

    hybrid = HybridFallDetector(lstm, config_blaze["fall_detection"])
    return pose, hybrid


def extract_all_33(results):
    """MediaPipe results'tan ham 33 landmark çıkar."""
    if results.pose_landmarks is None:
        return None
    return np.array([
        [lm.x, lm.y, lm.z, lm.visibility]
        for lm in results.pose_landmarks.landmark
    ], dtype=np.float32)


def run_camera(config_lstm, config_blaze, logger, output_log=None, max_seconds=0):
    """Canlı kamera modu."""
    cam_cfg = config_lstm["camera"]
    alert_cfg = config_lstm["alert"]
    display_cfg = config_lstm.get("display", {})
    safe_regions = config_blaze.get("fall_detection", {}).get("safe_regions", [])

    init = init_systems(config_lstm, config_blaze, logger)
    if init is None:
        return 1
    pose, hybrid = init

    alert_system = AlertSystem(alert_cfg)

    cap = cv2.VideoCapture(cam_cfg["id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    cap.set(cv2.CAP_PROP_FPS, cam_cfg["fps"])

    if not cap.isOpened():
        logger.error("Kamera açılamadı!")
        return 1

    logger.info("Hybrid sistem hazır (LSTM + BlazePose). Cikis: 'q'")
    if safe_regions:
        logger.info(f"Safe regions: {len(safe_regions)} adet")

    fps_buf = []
    last_t = time.time()
    session_start = time.time()
    frame_idx = 0
    fall_count = 0
    warning_count = 0
    results_log = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            now = time.time()
            dt = now - last_t
            last_t = now
            fps = 1.0 / dt if dt > 0 else 0
            fps_buf.append(fps)
            if len(fps_buf) > 30:
                fps_buf.pop(0)
            avg_fps = sum(fps_buf) / len(fps_buf)

            landmarks_13, results = pose.process_frame(frame)
            all_33 = extract_all_33(results)
            feature_vec = pose.extract_feature_vector(landmarks_13)

            state, score, debug = hybrid.process(all_33, feature_vec)

            if display_cfg.get("show_landmarks", True):
                frame = pose.draw_landmarks(frame, results)

            h, w = frame.shape[:2]
            if safe_regions:
                frame = draw_safe_regions(frame, safe_regions, h, w)
            frame = draw_overlay(frame, state, score, debug, avg_fps)

            if state == HybridState.CONFIRMED_FALL:
                fall_count += 1
                if hybrid.is_alert_state(state):
                    alert_system.trigger_alert(frame, score, debug)
            elif state == HybridState.WARNING:
                warning_count += 1

            if output_log:
                results_log.append({
                    "frame": frame_idx,
                    "time": round(now - session_start, 3),
                    "state": state.value,
                    "score": round(score, 3),
                    "lstm_state": debug.get("lstm_state"),
                    "blaze_state": debug.get("blaze_state"),
                })

            cv2.imshow("Hybrid Fall Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                hybrid.reset()
                logger.info("Detector reset")
            elif key == ord('s'):
                alert_system.save_screenshot(frame)

            frame_idx += 1
            if max_seconds > 0 and (time.time() - session_start) >= max_seconds:
                break

    except KeyboardInterrupt:
        logger.info("Kullanici durdurdu")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        alert_system.cleanup()

        logger.info(f"\nOzet: {frame_idx} frame")
        logger.info(f"  CONFIRMED_FALL: {fall_count}")
        logger.info(f"  WARNING:        {warning_count}")
        logger.info(f"  Ortalama FPS:   {avg_fps:.1f}")

        if output_log and results_log:
            with open(output_log, "w", encoding="utf-8") as f:
                json.dump({
                    "frame_count": frame_idx,
                    "fall_count": fall_count,
                    "warning_count": warning_count,
                    "frames": results_log,
                }, f, indent=2)
            logger.info(f"  Log: {output_log}")
    return 0


def run_video(video_path, config_lstm, config_blaze, logger, output_log=None):
    """Video dosyası modu."""
    display_cfg = config_lstm.get("display", {})
    safe_regions = config_blaze.get("fall_detection", {}).get("safe_regions", [])

    init = init_systems(config_lstm, config_blaze, logger)
    if init is None:
        return 1
    pose, hybrid = init

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Video acilamadi: {video_path}")
        return 1

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video: {video_path} ({total_frames} frame)")

    fall_count = 0
    warning_count = 0
    frame_idx = 0
    results_log = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        landmarks_13, results = pose.process_frame(frame)
        all_33 = extract_all_33(results)
        feature_vec = pose.extract_feature_vector(landmarks_13)

        state, score, debug = hybrid.process(all_33, feature_vec)

        if display_cfg.get("show_landmarks", True):
            frame = pose.draw_landmarks(frame, results)
        h, w = frame.shape[:2]
        if safe_regions:
            frame = draw_safe_regions(frame, safe_regions, h, w)
        frame = draw_overlay(frame, state, score, debug, 0)

        if state == HybridState.CONFIRMED_FALL:
            fall_count += 1
        elif state == HybridState.WARNING:
            warning_count += 1

        if output_log:
            results_log.append({
                "frame": frame_idx,
                "state": state.value,
                "lstm_state": debug.get("lstm_state"),
                "blaze_state": debug.get("blaze_state"),
                "score": round(score, 3),
            })

        if display_cfg.get("show_video", True):
            cv2.imshow("Hybrid Fall Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    logger.info(f"\nOzet: {frame_idx} frame")
    logger.info(f"  CONFIRMED_FALL: {fall_count} ({fall_count/max(frame_idx,1):.1%})")
    logger.info(f"  WARNING:        {warning_count} ({warning_count/max(frame_idx,1):.1%})")

    if output_log:
        with open(output_log, "w", encoding="utf-8") as f:
            json.dump({
                "source": video_path,
                "total_frames": frame_idx,
                "fall_count": fall_count,
                "warning_count": warning_count,
                "frames": results_log,
            }, f, indent=2)
        logger.info(f"  Log: {output_log}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Hybrid Fall Detection (Production)")
    parser.add_argument("--lstm-config", default="config.json")
    parser.add_argument("--blaze-config",
                        default="../blazepose_project/config.json")
    parser.add_argument("--video", default=None, help="Video dosyası (yoksa kamera)")
    parser.add_argument("--log-json", default=None)
    parser.add_argument("--max-seconds", type=int, default=0)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    os.chdir(project_root)

    config_lstm = load_config(args.lstm_config)
    blaze_path = (project_root / args.blaze_config).resolve()
    with open(blaze_path) as f:
        config_blaze = json.load(f)

    logger = setup_logging(config_lstm["logging"])

    logger.info("=" * 60)
    logger.info("HYBRID Yasli Dusme Algilama Sistemi (BlazePose + LSTM)")
    logger.info("=" * 60)

    if args.video:
        return run_video(args.video, config_lstm, config_blaze, logger, args.log_json)
    else:
        return run_camera(config_lstm, config_blaze, logger,
                          args.log_json, args.max_seconds)


if __name__ == "__main__":
    sys.exit(main())
