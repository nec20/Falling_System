"""
Yaşlı Düşme Algılama Sistemi - Ana Program
MediaPipe BlazePose + Açı Analizi + Uyarı Sistemi
"""

import cv2
import json
import time
import logging
import argparse
import os
import sys
import io
from pathlib import Path

# Windows cp1254 stdout için UTF-8 wrap (Turkish karakterler + emoji)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from pose_detector import PoseDetector
from angle_calculator import AngleCalculator
from fall_detector import FallDetector, FallState
from alert_system import AlertSystem


# Renkler (BGR)
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_ORANGE = (0, 165, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_GRAY = (128, 128, 128)
COLOR_CYAN = (255, 255, 0)
COLOR_PINK = (200, 100, 255)

STATE_COLORS = {
    FallState.UNKNOWN: COLOR_WHITE,
    FallState.INVALID: COLOR_GRAY,
    FallState.NORMAL: COLOR_GREEN,
    FallState.SUSPICIOUS: COLOR_YELLOW,
    FallState.FALL: COLOR_ORANGE,
    FallState.LYING: COLOR_ORANGE,
    FallState.SAFE_REGION: COLOR_CYAN,
    FallState.CONFIRMED_FALL: COLOR_RED,
}


def setup_logging(config: dict):
    """Logging ayarla."""
    log_level = getattr(logging, config.get("log_level", "INFO"))
    log_file = config.get("log_file", "logs/fall_detection.log")

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return logging.getLogger("FallDetection")


def load_config(config_path: str = "config.json") -> dict:
    """Konfigürasyon dosyasını yükle."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def draw_safe_regions(frame, regions: list, display_config: dict):
    """Yatak/sandalye bölgelerini frame'e çiz."""
    if not display_config.get("show_safe_regions", True):
        return frame
    h, w = frame.shape[:2]
    for region in regions:
        x1 = int(region.get("x1", 0) * w)
        y1 = int(region.get("y1", 0) * h)
        x2 = int(region.get("x2", 1) * w)
        y2 = int(region.get("y2", 1) * h)
        # Yarı saydam dolu dikdörtgen
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_CYAN, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        # Sınır + isim
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_CYAN, 2)
        cv2.putText(frame, region.get("name", "safe"), (x1 + 5, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1)
    return frame


def draw_overlay(frame, state: FallState, confidence: float,
                  debug_info: dict, fps: float, display_config: dict):
    """Frame üzerine bilgi overlay'i çiz."""
    h, w = frame.shape[:2]

    # Üst bar (durum)
    color = STATE_COLORS.get(state, COLOR_WHITE)
    cv2.rectangle(frame, (0, 0), (w, 60), COLOR_BLACK, -1)
    cv2.rectangle(frame, (0, 0), (w, 60), color, 3)

    state_text = f"{state.value} ({confidence:.0%})"
    cv2.putText(frame, state_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    # FPS
    if display_config.get("show_fps", True):
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (w - 150, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)

    # Onay penceresi progress bar (LYING durumunda)
    if debug_info:
        lying_elapsed = debug_info.get("lying_elapsed", 0.0)
        needed = debug_info.get("confirmation_needed", 8.0)
        if lying_elapsed > 0 and needed > 0:
            progress = min(lying_elapsed / needed, 1.0)
            bar_x1 = 10
            bar_x2 = w - 10
            bar_y = 70
            bar_h = 18
            # Arkaplan
            cv2.rectangle(frame, (bar_x1, bar_y),
                          (bar_x2, bar_y + bar_h), COLOR_GRAY, -1)
            # Dolgu (renk progress'e göre)
            fill_color = COLOR_RED if progress >= 1.0 else COLOR_ORANGE
            fill_w = int((bar_x2 - bar_x1) * progress)
            cv2.rectangle(frame, (bar_x1, bar_y),
                          (bar_x1 + fill_w, bar_y + bar_h), fill_color, -1)
            cv2.rectangle(frame, (bar_x1, bar_y),
                          (bar_x2, bar_y + bar_h), COLOR_WHITE, 1)
            # Metin
            txt = f"Onay: {lying_elapsed:.1f}/{needed:.0f}s"
            cv2.putText(frame, txt, (bar_x1 + 10, bar_y + bar_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

    # Debug bilgileri
    if display_config.get("show_angles", True) and debug_info:
        y = h - 170
        debug_lines = [
            f"Govde Acisi: {debug_info.get('torso_angle', 0):.1f}°",
            f"Bas Yuksekligi: {debug_info.get('head_height', 0):.2f}",
            f"Vucut Orani: {debug_info.get('body_ratio', 0):.2f}",
            f"Hiz: {debug_info.get('velocity', 0):+.2f}",
            f"Suphe: {debug_info.get('suspicious_frames', 0)}",
            f"Ankle vis: {debug_info.get('ankle_visibility', 0):.2f}",
            f"Bolge: {debug_info.get('safe_region') or '-'}",
        ]
        for line in debug_lines:
            cv2.putText(frame, line, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)
            y += 22

    # SAFE_REGION (yatakta yatış) - cyan ipucu
    if state == FallState.SAFE_REGION:
        region_name = debug_info.get("safe_region", "safe")
        cv2.rectangle(frame, (0, 0), (w-1, h-1), COLOR_CYAN, 4)
        text = f"GUVENLI: {region_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
        cv2.putText(frame, text, ((w - tw)//2, h - 30),
                    font, 1.0, COLOR_CYAN, 2)

    # INVALID (görünürlük yetersiz) - gri uyarı
    if state == FallState.INVALID:
        text = "POSE GUVENILMEZ - Kamera uzaklasin"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(text, font, 0.7, 2)
        cv2.putText(frame, text, ((w - tw)//2, h - 30),
                    font, 0.7, COLOR_GRAY, 2)

    # CONFIRMED_FALL alarm yanıp sönmesi
    if state == FallState.CONFIRMED_FALL:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), COLOR_RED, 10)
        text = "DUSME ONAYLANDI!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.8
        thickness = 4
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(frame, text, ((w - tw)//2, (h + th)//2),
                    font, scale, COLOR_RED, thickness)
    elif state == FallState.LYING:
        # Sarı border (henüz onaylanmadı)
        cv2.rectangle(frame, (0, 0), (w-1, h-1), COLOR_ORANGE, 5)

    return frame


def run_camera(config: dict, logger, output_log: str = None, max_seconds: int = 0):
    """Ana çalışma döngüsü - kamera modu."""
    cam_cfg = config["camera"]
    pose_cfg = config["pose_detection"]
    detect_cfg = config["fall_detection"]
    alert_cfg = config["alert"]
    display_cfg = config["display"]

    # Modülleri başlat
    logger.info("Modüller başlatılıyor...")
    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"]
    )
    fall_detector = FallDetector(detect_cfg)
    alert_system = AlertSystem(alert_cfg)
    frame_results = []  # JSON log için
    fall_count = 0
    frame_idx = 0
    session_start = time.time()

    # Kamera aç
    logger.info(f"Kamera {cam_cfg['id']} açılıyor...")
    cap = cv2.VideoCapture(cam_cfg["id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    cap.set(cv2.CAP_PROP_FPS, cam_cfg["fps"])

    if not cap.isOpened():
        logger.error("Kamera açılamadı!")
        return

    logger.info("✅ Sistem hazır. Çıkmak için 'q' basın.")

    fps_buffer = []
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame okunamadı")
                continue

            # FPS hesapla
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time
            fps = 1.0 / dt if dt > 0 else 0
            fps_buffer.append(fps)
            if len(fps_buffer) > 30:
                fps_buffer.pop(0)
            avg_fps = sum(fps_buffer) / len(fps_buffer)

            # 1. Pose tespiti
            landmarks, results = pose_detector.process_frame(frame)

            # 2. Görselleştirme (landmarks çiz)
            if display_cfg.get("show_landmarks", True):
                frame = pose_detector.draw_landmarks(frame, results)

            # 2.5 Güvenli bölgeleri çiz (yatak, sandalye)
            frame = draw_safe_regions(frame,
                                        detect_cfg.get("safe_regions", []),
                                        display_cfg)

            # 3. Özellik çıkarma
            features = None
            if landmarks is not None and pose_detector.is_pose_valid(landmarks):
                features = AngleCalculator.extract_features(landmarks)

            # 4. Düşme tespiti
            state, confidence, debug_info = fall_detector.detect(features)

            # JSON log kaydı
            if output_log:
                frame_results.append({
                    "frame": frame_idx,
                    "timestamp": round(time.time() - session_start, 3),
                    "state": state.value,
                    "confidence": round(confidence, 4),
                    "torso_angle": round(debug_info.get("torso_angle", 0), 2),
                    "head_height": round(debug_info.get("head_height", 0), 4),
                    "velocity": round(debug_info.get("velocity", 0), 4),
                    "lying_elapsed": round(debug_info.get("lying_elapsed", 0), 2),
                    "ankle_vis": round(debug_info.get("ankle_visibility", 0), 2),
                    "safe_region": debug_info.get("safe_region"),
                    "has_pose": features is not None
                })

            if state == FallState.CONFIRMED_FALL:
                fall_count += 1

            # 5. Alarm (yalnızca CONFIRMED_FALL)
            if fall_detector.is_alert_state(state):
                alert_system.trigger_alert(frame, confidence, debug_info)

            # 6. Overlay
            frame = draw_overlay(frame, state, confidence,
                                  debug_info, avg_fps, display_cfg)

            # 7. Görüntü
            if display_cfg.get("show_video", True):
                cv2.imshow("Fall Detection - BlazePose", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    fall_detector.reset()
                    logger.info("Detector resetlendi")
                elif key == ord('s'):
                    # Manuel screenshot
                    alert_system.save_screenshot(frame)

            frame_idx += 1

            # Max süre kontrolü (test için)
            if max_seconds > 0 and (time.time() - session_start) >= max_seconds:
                logger.info(f"Max süre ({max_seconds}s) doldu")
                break

    except KeyboardInterrupt:
        logger.info("Kullanıcı tarafından durduruldu")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()
        alert_system.cleanup()

        # JSON log kaydet
        if output_log:
            summary = {
                "mode": "camera",
                "source": f"camera_id={cam_cfg['id']}",
                "total_frames": frame_idx,
                "fall_frames": fall_count,
                "fall_ratio": fall_count / max(frame_idx, 1),
                "duration_seconds": time.time() - session_start,
                "config": detect_cfg,
                "frames": frame_results
            }
            with open(output_log, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            logger.info(f"📊 Sonuçlar kaydedildi: {output_log}")

        logger.info("Sistem kapatıldı")


def run_video(video_path: str, config: dict, logger, output_log: str = None):
    """Video dosyası üzerinde test."""
    pose_cfg = config["pose_detection"]
    detect_cfg = config["fall_detection"]
    alert_cfg = config["alert"]
    display_cfg = config["display"]

    # Email'i kapat (test modunda)
    alert_cfg["enable_email"] = False
    alert_cfg["enable_buzzer"] = False

    pose_detector = PoseDetector(
        min_detection_confidence=pose_cfg["min_detection_confidence"],
        min_tracking_confidence=pose_cfg["min_tracking_confidence"],
        model_complexity=pose_cfg["model_complexity"]
    )
    fall_detector = FallDetector(detect_cfg)
    alert_system = AlertSystem(alert_cfg)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Video açılamadı: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video: {video_path} ({total_frames} frame)")

    fall_count = 0
    frame_idx = 0
    frame_results = []  # JSON log için

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            landmarks, results = pose_detector.process_frame(frame)
            frame = pose_detector.draw_landmarks(frame, results)
            frame = draw_safe_regions(frame,
                                        detect_cfg.get("safe_regions", []),
                                        display_cfg)

            features = None
            if landmarks is not None:
                features = AngleCalculator.extract_features(landmarks)

            state, confidence, debug_info = fall_detector.detect(features)

            # JSON log kaydı
            frame_results.append({
                "frame": frame_idx,
                "state": state.value,
                "confidence": round(confidence, 4),
                "torso_angle": round(debug_info.get("torso_angle", 0), 2),
                "head_height": round(debug_info.get("head_height", 0), 4),
                "velocity": round(debug_info.get("velocity", 0), 4),
                "lying_elapsed": round(debug_info.get("lying_elapsed", 0), 2),
                "ankle_vis": round(debug_info.get("ankle_visibility", 0), 2),
                "safe_region": debug_info.get("safe_region"),
                "has_pose": features is not None
            })

            if state == FallState.CONFIRMED_FALL:
                fall_count += 1
                if alert_system.trigger_alert(frame, confidence, debug_info):
                    logger.info(f"Frame {frame_idx}: DÜŞME ONAYLANDI (güven: {confidence:.2%})")

            frame = draw_overlay(frame, state, confidence, debug_info, 0, display_cfg)

            cv2.imshow("Fall Detection - Video Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_idx += 1

        logger.info(f"\nÖzet: {fall_count}/{frame_idx} frame'de düşme algılandı")

        # JSON log kaydet
        if output_log:
            summary = {
                "mode": "video",
                "source": video_path,
                "total_frames": frame_idx,
                "fall_frames": fall_count,
                "fall_ratio": fall_count / max(frame_idx, 1),
                "config": detect_cfg,
                "frames": frame_results
            }
            with open(output_log, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            logger.info(f"📊 Sonuçlar kaydedildi: {output_log}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_detector.close()


def main():
    parser = argparse.ArgumentParser(description="Yaşlı Düşme Algılama Sistemi")
    parser.add_argument("--config", default="config.json", help="Konfigürasyon dosyası")
    parser.add_argument("--video", default=None, help="Test için video dosyası yolu")
    parser.add_argument("--log-json", default=None,
                        help="Sonuçları JSON dosyasına kaydet (örn: results.json)")
    parser.add_argument("--max-seconds", type=int, default=0,
                        help="Kamera modunda max çalışma süresi (sn). 0 = sınırsız")
    args = parser.parse_args()

    # Çalışma dizinini script'in olduğu yere ayarla (src/ -> proje kökü)
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    os.chdir(project_root)

    # Config yükle
    config = load_config(args.config)
    logger = setup_logging(config["logging"])

    logger.info("=" * 60)
    logger.info("Yaşlı Düşme Algılama Sistemi - BlazePose")
    logger.info("=" * 60)

    if args.video:
        run_video(args.video, config, logger, output_log=args.log_json)
    else:
        run_camera(config, logger, output_log=args.log_json,
                   max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
