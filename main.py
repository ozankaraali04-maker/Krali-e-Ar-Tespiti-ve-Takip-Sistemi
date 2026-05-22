import cv2
import csv
import time
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

VIDEO_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv"]
OUTPUT_FOLDER = "sonuclar"
CSV_FOLDER = "csv_kayitlari"

CONF_THRESHOLD = 0.80
LOCK_THRESHOLD = 0.80
MAX_TRAJECTORY_POINTS = 80

Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
Path(CSV_FOLDER).mkdir(exist_ok=True)


def find_best_model():
    models = list(Path("runs/detect").glob("queen_bee_model*/weights/best.pt"))

    if models:
        selected_model = max(models, key=lambda p: p.stat().st_mtime)
        print(f"Egitilmis model bulundu: {selected_model}")
        return str(selected_model)

    print("best.pt bulunamadi. yolov8n.pt kullaniliyor.")
    return "yolov8n.pt"


def find_all_videos():
    videos = []

    for ext in VIDEO_EXTENSIONS:
        videos.extend(Path(".").glob(f"*{ext}"))

    videos = [
        v for v in videos
        if not v.name.startswith("sonuc_")
        and v.parent.name != OUTPUT_FOLDER
    ]

    if not videos:
        print("Video bulunamadi.")
        exit()

    return videos


def smooth_point(points, new_point, alpha=0.30):
    if not points:
        return new_point

    last_x, last_y = points[-1]
    new_x, new_y = new_point

    x = int(last_x * (1 - alpha) + new_x * alpha)
    y = int(last_y * (1 - alpha) + new_y * alpha)

    return x, y


def draw_trajectory(frame, points):
    if len(points) < 2:
        return frame

    for i in range(1, len(points)):
        ratio = i / len(points)

        blue = int(255 * (1 - ratio))
        green = int(255 * ratio)
        red = int(90 * ratio)

        color = (blue, green, red)
        thickness = max(2, int(2 + ratio * 4))

        cv2.line(frame, points[i - 1], points[i], color, thickness)

    cv2.circle(frame, points[-1], 8, (0, 255, 255), -1)
    cv2.circle(frame, points[-1], 16, (0, 255, 255), 2)

    return frame


def draw_panel(frame, video_name, frame_no, conf, status, track_id, total_detections):
    cv2.rectangle(frame, (15, 15), (620, 210), (0, 0, 0), -1)

    cv2.putText(frame, "KRALICE ARI OTOMATIK TAKIP SISTEMI", (30, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)

    cv2.putText(frame, f"Video: {video_name}", (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(frame, f"Frame: {frame_no}", (30, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    cv2.putText(frame, f"Guven: %{conf * 100:.1f}", (30, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    cv2.putText(frame, f"Track ID: {track_id}", (30, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    cv2.putText(frame, f"Toplam Tespit: {total_detections}", (30, 195),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

    color = (0, 255, 0) if "TAKIP" in status else (0, 0, 255)

    cv2.putText(frame, f"Durum: {status}", (260, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)


def process_video(video_path, model):
    video_path = Path(video_path)
    video_name = video_path.stem

    output_video = Path(OUTPUT_FOLDER) / f"sonuc_{video_name}.mp4"
    csv_path = Path(CSV_FOLDER) / f"takip_{video_name}.csv"

    print("\n===================================")
    print(f"Video isleniyor: {video_path.name}")
    print("===================================")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Video acilamadi: {video_path.name}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if video_fps == 0:
        video_fps = 25

    writer_video = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (width, height)
    )

    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer_csv = csv.writer(csv_file)
    writer_csv.writerow(["frame", "time", "x", "y", "confidence", "status", "track_id"])

    trajectory_points = []
    locked_track_id = None
    queen_locked = False

    frame_no = 0
    last_conf = 0
    last_track_id = None
    total_detections = 0
    status = "KRALICE ARANIYOR"

    start_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_no += 1

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.25,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                conf = float(box.conf[0])

                if box.id is not None:
                    track_id = int(box.id[0])
                else:
                    track_id = -1

                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                detections.append({
                    "conf": conf,
                    "track_id": track_id,
                    "box": (x1, y1, x2, y2)
                })

        selected = None

        if detections:
            if queen_locked:
                for det in detections:
                    if det["track_id"] == locked_track_id:
                        selected = det
                        break

            if selected is None:
                selected = max(detections, key=lambda d: d["conf"])

                if selected["conf"] >= LOCK_THRESHOLD:
                    locked_track_id = selected["track_id"]
                    queen_locked = True
                    trajectory_points.clear()
                    print(f"Kralice kilitlendi: {video_path.name} | ID: {locked_track_id}")

        if selected is not None:
            x1, y1, x2, y2 = selected["box"]
            conf = selected["conf"]
            track_id = selected["track_id"]

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            if conf >= CONF_THRESHOLD:
                label = "KRALICE ARI"
                status = "TAKIP EDILIYOR"
                color = (0, 255, 0)
            else:
                label = "ADAY ARI"
                status = "DUSUK GUVEN"
                color = (0, 165, 255)

            smooth = smooth_point(trajectory_points, (center_x, center_y))
            trajectory_points.append(smooth)

            if len(trajectory_points) > MAX_TRAJECTORY_POINTS:
                trajectory_points.pop(0)

            last_conf = conf
            last_track_id = track_id
            total_detections += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"{label} %{conf * 100:.1f} ID:{track_id}",
                        (x1, max(y1 - 12, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

            cv2.circle(frame, (center_x, center_y), 6, (0, 0, 255), -1)

            writer_csv.writerow([
                frame_no,
                datetime.now().strftime("%H:%M:%S"),
                center_x,
                center_y,
                round(conf, 3),
                status,
                track_id
            ])

        else:
            if queen_locked:
                status = "KILITLI KRALICE KAYBOLDU"
            else:
                status = "KRALICE ARANIYOR"

        frame = draw_trajectory(frame, trajectory_points)
        draw_panel(frame, video_name, frame_no, last_conf, status, last_track_id, total_detections)

        writer_video.write(frame)

        if frame_no % 50 == 0:
            print(f"{video_path.name}: {frame_no} frame islendi...")

    cap.release()
    writer_video.release()
    csv_file.close()

    print(f"Tamamlandi: {video_path.name}")
    print(f"Sonuc video: {output_video}")
    print(f"CSV: {csv_path}")
    print(f"Sure: {time.time() - start_time:.1f} saniye")


model_path = find_best_model()
model = YOLO(model_path)

videos = find_all_videos()

print(f"Toplam {len(videos)} video bulundu.")

for video in videos:
    process_video(video, model)

print("\nTum videolar islendi.")
print(f"Sonuc videolari: {OUTPUT_FOLDER}")
print(f"CSV dosyalari: {CSV_FOLDER}")