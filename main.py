"""
╔══════════════════════════════════════════════════════════╗
║        AI Fire & Smoke Detection System                  ║
║  YOLOv8 + OpenCV + Email/WhatsApp Alerts + Evidence Save ║
╚══════════════════════════════════════════════════════════╝

Usage:
    python src/main.py train                        # train the model
    python src/main.py detect                       # webcam detection
    python src/main.py detect --source video.mp4    # video file detection

Optional alerts:
    Set EMAIL_ALERTS = True and fill in email credentials below.
    Set WHATSAPP_ALERTS = True and fill in Twilio credentials below.
"""

import cv2
import os
import time
import logging
import argparse
import smtplib
import threading
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not installed. Run: pip install ultralytics")
    exit(1)

# ─────────────────────────────────────────────────────────
# CONFIGURATION  — edit this section to customise
# ─────────────────────────────────────────────────────────

MODEL_PATH      = Path("models/fire.pt")
OUTPUT_DIR      = Path("outputs")
LOG_FILE        = OUTPUT_DIR / "detections.log"

FRAME_WIDTH     = 640       # resize width for faster processing
CONF_THRESHOLD  = 0.70      # minimum YOLO confidence to show a detection
MIN_BOX_AREA    = 5000      # ignore detections smaller than this (px²) — filters noise
ALERT_COOLDOWN  = 5         # seconds between save/notification alerts (not sound)

# Severity thresholds — bounding box area as fraction of frame area
SEVERITY_LOW    = 0.02      # box < 2%  of frame  → LOW
SEVERITY_MED    = 0.08      # box 2–8%  of frame  → MEDIUM
                            # box >= 8% of frame  → HIGH

# ── Email alerts (optional) ───────────────────────────────
EMAIL_ALERTS    = False                     # set True to enable
EMAIL_SENDER    = "your_email@gmail.com"
EMAIL_PASSWORD  = "your_app_password"       # Gmail App Password (not account password)
EMAIL_RECEIVER  = "receiver@example.com"
SMTP_HOST       = "smtp.gmail.com"
SMTP_PORT       = 587

# ── WhatsApp alerts via Twilio (optional) ────────────────
WHATSAPP_ALERTS     = False                 # set True to enable
TWILIO_SID          = "your_twilio_sid"
TWILIO_AUTH_TOKEN   = "your_twilio_auth_token"
TWILIO_FROM         = "whatsapp:+14155238886"   # Twilio sandbox number
TWILIO_TO           = "whatsapp:+1234567890"    # your WhatsApp number

# ── Class display config {class_name: (screen_label, BGR_color)} ──
CLASS_CONFIG = {
    "fire":  ("FIRE DETECTED",  (0,  50, 255)),   # red
    "smoke": ("SMOKE DETECTED", (160, 160, 160)),  # grey
}
DEFAULT_COLOR = (0, 220, 220)   # cyan for any other class

# ─────────────────────────────────────────────────────────
# SETUP — output folder + logging
# ─────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

def log(msg: str):
    """Print to console and append to log file."""
    print(msg)
    logging.info(msg)

# ─────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────

def load_model(path: Path) -> YOLO:
    """Load YOLOv8 model; exit with a clear message on failure."""
    if not path.exists():
        print(f"Model not found: {path}")
        print("Place your trained fire.pt inside the models/ folder.")
        exit(1)
    print(f"Loading model: {path}")
    try:
        model = YOLO(str(path))
        print(f"Model loaded — classes: {list(model.names.values())}")
        return model
    except Exception as e:
        print(f"Failed to load model: {e}")
        exit(1)

# ─────────────────────────────────────────────────────────
# ALERT FUNCTIONS
# ─────────────────────────────────────────────────────────

# ── Continuous alarm state ────────────────────────────────
_alarm_active  = threading.Event()  # set = fire present, clear = fire gone
_alarm_started = False              # ensures only one alarm thread is ever created


def _alarm_loop():
    """
    Runs in a background daemon thread.
    Beeps repeatedly (every 0.3 s) while _alarm_active is set.
    Pauses silently when _alarm_active is cleared (fire gone).
    """
    while True:
        _alarm_active.wait()        # block here until fire is detected
        try:
            import winsound
            winsound.Beep(1000, 300)
        except ImportError:
            try:
                os.system("printf '\\a'")
            except Exception:
                pass
        except Exception:
            pass
        time.sleep(0.3)


def start_alarm():
    """Signal the alarm thread to begin continuous beeping."""
    global _alarm_started
    _alarm_active.set()
    if not _alarm_started:
        threading.Thread(target=_alarm_loop, daemon=True).start()
        _alarm_started = True


def stop_alarm():
    """Signal the alarm thread to stop beeping."""
    _alarm_active.clear()


def play_sound():
    """One-shot beep used by email/WhatsApp alert triggers."""
    try:
        import winsound
        winsound.Beep(1000, 400)
    except ImportError:
        try:
            os.system("printf '\\a'")
        except Exception:
            pass

def send_notification(label: str):
    """Show a desktop notification using plyer (non-blocking)."""
    try:
        from plyer import notification
        notification.notify(
            title="Fire Alert!",
            message=f"{label} detected by AI Fire Detection System.",
            app_name="Fire Detection",
            timeout=5,
        )
    except ImportError:
        pass   # plyer not installed — skip silently
    except Exception as e:
        log(f"Notification failed: {e}")


def save_image(frame, label: str) -> Path:
    """Save annotated frame to outputs/ with a timestamped filename."""
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = label.lower().replace(" ", "_")
    path = OUTPUT_DIR / f"{safe}_{ts}.jpg"
    try:
        cv2.imwrite(str(path), frame)
        log(f"Evidence saved: {path}")
    except Exception as e:
        log(f"Image save failed: {e}")
    return path


def send_email_alert(image_path: Path, label: str):
    """Send an email with the detection screenshot attached (runs in background thread)."""
    if not EMAIL_ALERTS:
        return
    try:
        msg = MIMEMultipart()
        msg["Subject"] = f"FIRE ALERT: {label} detected!"
        msg["From"]    = EMAIL_SENDER
        msg["To"]      = EMAIL_RECEIVER

        body = MIMEText(
            f"Alert: {label} was detected by the AI Fire Detection System.\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Evidence image attached."
        )
        msg.attach(body)

        if image_path.exists():
            with open(image_path, "rb") as f:
                img_attachment = MIMEImage(f.read(), name=image_path.name)
            msg.attach(img_attachment)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(EMAIL_SENDER, EMAIL_PASSWORD)
            server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())

        log(f"Email alert sent to {EMAIL_RECEIVER}")
    except Exception as e:
        log(f"Email alert failed: {e}")


def send_whatsapp_alert(label: str):
    """Send a WhatsApp message via Twilio (runs in background thread)."""
    if not WHATSAPP_ALERTS:
        return
    try:
        from twilio.rest import Client
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        client.messages.create(
            body=f"FIRE ALERT: {label} detected at {datetime.now().strftime('%H:%M:%S')}!",
            from_=TWILIO_FROM,
            to=TWILIO_TO,
        )
        log(f"WhatsApp alert sent to {TWILIO_TO}")
    except ImportError:
        log("Twilio not installed. Run: pip install twilio")
    except Exception as e:
        log(f"WhatsApp alert failed: {e}")


def trigger_alerts(frame, label: str, image_path: Path):
    """Fire all alerts in background threads so they don't block the video loop."""
    threading.Thread(target=play_sound, daemon=True).start()
    threading.Thread(target=send_notification, args=(label,), daemon=True).start()
    if EMAIL_ALERTS:
        threading.Thread(
            target=send_email_alert, args=(image_path, label), daemon=True
        ).start()
    if WHATSAPP_ALERTS:
        threading.Thread(
            target=send_whatsapp_alert, args=(label,), daemon=True
        ).start()

# ─────────────────────────────────────────────────────────
# SEVERITY ESTIMATION
# ─────────────────────────────────────────────────────────

def get_severity(box_area: float, frame_area: float) -> str:
    ratio = box_area / frame_area
    if ratio >= SEVERITY_MED:
        return "HIGH"
    elif ratio >= SEVERITY_LOW:
        return "MEDIUM"
    return "LOW"

# ─────────────────────────────────────────────────────────
# DRAWING HELPERS
# ─────────────────────────────────────────────────────────

def draw_box(frame, x1, y1, x2, y2, label: str, conf: float,
             color: tuple, severity: str):
    """Draw bounding box with label background and severity badge."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label} {conf:.0%}"
    if severity:
        text += f"  [{severity}]"

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_y = max(y1 - 4, th + 6)
    cv2.rectangle(frame, (x1, label_y - th - 6), (x1 + tw + 6, label_y + 2), color, -1)
    cv2.putText(frame, text, (x1 + 3, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def draw_hud(frame, fps: float, detections: list, confirmed: bool = False):
    """Draw FPS counter (top-left), large status overlay, and bottom banner.

    confirmed: True when fire has passed the multi-frame check — shows FIRE DETECTED.
               False shows SAFE even if raw detections exist (not yet confirmed).
    """
    h, w = frame.shape[:2]

    # ── FPS — top left ──────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    smoke_active = any("SMOKE" in d for d in detections)

    # ── Large centred status text ────────────────────────
    if confirmed:
        status_text  = "FIRE DETECTED!"
        status_color = (0, 0, 255)          # red
    elif smoke_active:
        status_text  = "SMOKE DETECTED!"
        status_color = (160, 160, 160)      # grey
    else:
        status_text  = "SAFE"
        status_color = (0, 200, 0)          # green

    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 1.4
    thickness  = 3
    (tw, th), _ = cv2.getTextSize(status_text, font, font_scale, thickness)
    tx = (w - tw) // 2
    ty = 70

    # Shadow for readability
    cv2.putText(frame, status_text, (tx + 2, ty + 2), font, font_scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, status_text, (tx, ty),          font, font_scale, status_color, thickness)

    # ── Bottom status banner ─────────────────────────────
    if confirmed:
        cv2.rectangle(frame, (0, h - 52), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "ALERT: FIRE DETECTED", (12, h - 14),
                    cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2)
    elif detections:
        cv2.rectangle(frame, (0, h - 52), (w, h), (0, 100, 180), -1)
        cv2.putText(frame, "Detecting... (confirming)", (12, h - 14),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
    else:
        cv2.rectangle(frame, (0, h - 52), (w, h), (0, 130, 0), -1)
        cv2.putText(frame, "SAFE — No fire or smoke detected", (12, h - 14),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
# ─────────────────────────────────────────────────────────
# DETECTION — per frame
# ─────────────────────────────────────────────────────────

def run_detection(model: YOLO, frame):
    """
    Run YOLOv8 inference on one frame.
    Returns annotated frame and list of detected label strings.

    Filters applied (all three must pass):
      1. confidence > CONF_THRESHOLD
      2. class name must be "fire" or "smoke" (no stray COCO classes)
      3. bounding box area > MIN_BOX_AREA  (removes tiny noise detections)
    """
    fh, fw     = frame.shape[:2]
    frame_area = fw * fh
    results    = model(frame, verbose=False, conf=CONF_THRESHOLD)
    detected   = []

    for result in results:
        for box in result.boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id].lower()
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ── Filter 1: confidence (already pre-filtered by YOLO,
            #    but we double-check for the strict fire threshold)
            if conf < CONF_THRESHOLD:
                continue

            # ── Filter 2: only known fire/smoke classes
            if cls_name not in CLASS_CONFIG:
                continue

            # ── Filter 3: ignore tiny bounding boxes (noise / reflections)
            box_area = (x2 - x1) * (y2 - y1)
            if box_area < MIN_BOX_AREA:
                continue

            cfg      = CLASS_CONFIG[cls_name]
            label    = cfg[0]
            color    = cfg[1]
            severity = get_severity(box_area, frame_area) if cls_name == "fire" else ""

            draw_box(frame, x1, y1, x2, y2, label, conf, color, severity)
            detected.append(label)

    return frame, detected

# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AI Fire Detection System")
    parser.add_argument(
        "--source", default="0",
        help="Video source: 0 for webcam, or path to a video file"
    )
    args   = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    model = load_model(MODEL_PATH)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open video source: {source}")
        exit(1)

    cv2.namedWindow("Fire Detection System", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Fire Detection System", FRAME_WIDTH, 480)

    log("=" * 55)
    log("Fire Detection System started")
    log(f"  Source  : {source}")
    log(f"  Model   : {MODEL_PATH}")
    log(f"  Outputs : {OUTPUT_DIR}")
    log("  Press Q to quit")
    log("=" * 55)

    last_alert      = 0.0
    prev_time       = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No more frames or camera disconnected. Exiting.")
            break

        # Resize for speed while keeping aspect ratio
        fh, fw = frame.shape[:2]
        frame  = cv2.resize(frame, (FRAME_WIDTH, int(fh * FRAME_WIDTH / fw)))

        # Detect
        frame, detected = run_detection(model, frame)

        # FPS
        now      = time.time()
        fps      = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # ── Single-frame fire check (no delay) ───────────
        fire_detections = [d for d in detected if "FIRE" in d]
        fire_confirmed  = len(fire_detections) > 0

        # ── Continuous alarm: start/stop with fire ────────
        if fire_confirmed:
            start_alarm()
        else:
            stop_alarm()

        # HUD
        draw_hud(frame, fps, detected, confirmed=fire_confirmed)

        # Save evidence + notifications (cooldown applies here only)
        if fire_confirmed and (now - last_alert) >= ALERT_COOLDOWN:
            label_str = ", ".join(sorted(set(fire_detections)))
            log(f"FIRE DETECTED: {label_str}")
            img_path = save_image(frame, fire_detections[0])
            # email / WhatsApp in background — sound already handled by alarm
            if EMAIL_ALERTS:
                threading.Thread(
                    target=send_email_alert, args=(img_path, label_str), daemon=True
                ).start()
            if WHATSAPP_ALERTS:
                threading.Thread(
                    target=send_whatsapp_alert, args=(label_str,), daemon=True
                ).start()
            threading.Thread(
                target=send_notification, args=(label_str,), daemon=True
            ).start()
            last_alert = now

        cv2.imshow("Fire Detection System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()
    log("System stopped.")


# ─────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────

def train_model():
    """
    Train YOLOv8 on the fire/smoke dataset.
    Paths are relative to the project root (one level above src/).
    After training, best.pt is copied to models/fire.pt automatically.
    """
    import shutil

    # Resolve paths relative to project root (parent of src/)
    ROOT       = Path(__file__).resolve().parent.parent
    base_model = ROOT / "yolov8n.pt"
    data_yaml  = ROOT / "data.yaml"
    models_dir = ROOT / "models"

    # Safety checks
    if not base_model.exists():
        print(f"Base model not found: {base_model}")
        print("Download it with: python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"")
        exit(1)

    if not data_yaml.exists():
        print(f"data.yaml not found: {data_yaml}")
        exit(1)

    print("=" * 55)
    print("Starting YOLOv8 training...")
    print(f"  Base model : {base_model}")
    print(f"  Data       : {data_yaml}")
    print(f"  Epochs     : 20  |  Image size: 640")
    print("=" * 55)

    model = YOLO(str(base_model))
    model.train(
        data=str(data_yaml),
        epochs=20,
        imgsz=640,
        project=str(ROOT / "runs"),
        name="train",
        exist_ok=True,
    )

    # Copy best weights → models/fire.pt
    best_weights = ROOT / "runs" / "train" / "weights" / "best.pt"
    if best_weights.exists():
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / "fire.pt"
        shutil.copy(str(best_weights), str(dest))
        print(f"\nTraining complete!")
        print(f"Best weights saved to: {dest}")
        print("You can now run detection with: python src/main.py detect")
    else:
        print(f"\nTraining finished but best.pt not found at: {best_weights}")
        print("Check the runs/ folder manually.")


# ─────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # Determine command: train | detect (default)
    command = sys.argv[1] if len(sys.argv) > 1 else "detect"

    if command == "train":
        # Remove "train" from argv so argparse in main() isn't confused
        sys.argv.pop(1)
        train_model()

    elif command == "detect":
        sys.argv.pop(1)   # remove "detect" so --source still works
        main()

    else:
        print(f"Unknown command: '{command}'")
        print("Usage:")
        print("  python src/main.py train              # train the model")
        print("  python src/main.py detect             # run webcam detection")
        print("  python src/main.py detect --source video.mp4  # run on video file")