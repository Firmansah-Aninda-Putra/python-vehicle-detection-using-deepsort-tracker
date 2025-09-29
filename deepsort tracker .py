import os
import cv2
import time
import math
import numpy as np
import threading
import queue
import sqlite3
import pathlib
import pandas as pd
from io import BytesIO
import asyncio
import concurrent.futures
import psutil
import onnxruntime as ort
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
# Import Deep SORT tracker dari deep_sort_realtime
from deep_sort_realtime.deepsort_tracker import DeepSort

# Compatibility with WindowsPath (if needed)
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

# Configure ONNX Runtime for better CPU performance
ort.set_default_logger_severity(3)
CPU_THREADS = max(4, psutil.cpu_count(logical=True) - 1)

app = FastAPI()

# Define BASE_DIR for absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ---------------------------------------------------------------
# Fungsi untuk Bounding Box Refinement dengan scale_factor 0.4
# ---------------------------------------------------------------
def refine_bbox(bbox, scale_factor=0.4):
    """
    Mengecilkan ukuran bounding box dengan scale_factor.
    bbox: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    new_w = w * scale_factor
    new_h = h * scale_factor
    new_x1 = int(cx - new_w / 2)
    new_y1 = int(cy - new_h / 2)
    new_x2 = int(cx + new_w / 2)
    new_y2 = int(cy + new_h / 2)
    return [new_x1, new_y1, new_x2, new_y2]

# ---------------------------------------------------------------
# Global Deep SORT Tracker Configuration
# ---------------------------------------------------------------
deep_sort_trackers = {}  # { cam_id: DeepSort instance }
DEEPSORT_MAX_AGE = 30
DEEPSORT_N_INIT = 3
DEEPSORT_MAX_COSINE_DISTANCE = 0.2
DEEPSORT_NN_BUDGET = 100

# ---------------------------------------------------------------
# Camera, Model, dan Global Variable Configuration
# ---------------------------------------------------------------
CAMERAS = {
    "psc": {
        "name": "JEMBATAN PENYEBERANGAN PSC",
        "rtsp": "rtsp://olean:cctvmadiun123@10.10.122.33:554/streaming/channels/2"
    },
    "trotoar": {
        "name": "JALAN URIP SUMOHARJO",
        "rtsp": "rtsp://admin:dishub2024@10.10.77.130:554/cam/realmonitor?chh"
    },
    "tugu": {
        "name": "TUGU 0 KM MADIUN",
        "rtsp": "rtsp://admin:kominfo123@10.10.122.62:554"
    },
    "gajah": {
        "name": "JALAN GAJAH MADA ARAH SELATAN",
        "rtsp": "rtsp://admin:kominfo123@10.10.122.78:554"
    }
}

CAMERA_SETTINGS = {
    "target_resolution": (640, 480),
    "skip_frames": 3,
    "reconnect_timeout": 5
}

TARGET_CLASSES = ['car', 'motorcycle', 'truck', 'bus', 'person', 'bicycle']

available_models = {
    "yolov8s": os.path.join(BASE_DIR, "yolov8s.pt"),
    "yolov8x": os.path.join(BASE_DIR, "yolov8x.pt"),
    "yolov8n": os.path.join(BASE_DIR, "yolov8n.pt")
}

current_model_name = "yolov8n"
model_lock = threading.Lock()
inference_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

def load_optimized_model(model_path):
    model = YOLO(model_path)
    return model

current_model = load_optimized_model(available_models[current_model_name])

counts_per_camera = {}
latest_frames = {}
frame_rates = {}
polygons = {}  # Dictionary to store polygon data for each camera

detection_threads = {}
capture_threads = {}

# ---------------------------------------------------------------
# Database Setup (tidak berubah)
# ---------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS detection_counts (
            date TEXT,
            camera_id TEXT,
            car INTEGER,
            motorcycle INTEGER,
            truck INTEGER,
            bus INTEGER,
            person INTEGER,
            bicycle INTEGER,
            PRIMARY KEY (date, camera_id)
        )
    ''')
    conn.commit()
    conn.close()

def store_daily_counts():
    today = time.strftime("%Y-%m-%d")
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    c = conn.cursor()
    for cam_id, count_dict in counts_per_camera.items():
        c.execute("SELECT * FROM detection_counts WHERE date=? AND camera_id=?", (today, cam_id))
        row = c.fetchone()
        if row:
            new_counts = (
                count_dict.get('car', 0) + row[2],
                count_dict.get('motorcycle', 0) + row[3],
                count_dict.get('truck', 0) + row[4],
                count_dict.get('bus', 0) + row[5],
                count_dict.get('person', 0) + row[6],
                count_dict.get('bicycle', 0) + row[7],
                today, cam_id
            )
            c.execute('''
                UPDATE detection_counts
                SET car=?, motorcycle=?, truck=?, bus=?, person=?, bicycle=?
                WHERE date=? AND camera_id=?
            ''', new_counts)
        else:
            c.execute('''
                INSERT INTO detection_counts (date, camera_id, car, motorcycle, truck, bus, person, bicycle)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                today, cam_id,
                count_dict.get('car', 0),
                count_dict.get('motorcycle', 0),
                count_dict.get('truck', 0),
                count_dict.get('bus', 0),
                count_dict.get('person', 0),
                count_dict.get('bicycle', 0)
            ))
    conn.commit()
    conn.close()

def periodic_db_store():
    while True:
        time.sleep(60)
        try:
            store_daily_counts()
            print("Daily counts stored.")
        except Exception as e:
            print(f"Error storing counts: {e}")

init_db()
db_thread = threading.Thread(target=periodic_db_store, daemon=True)
db_thread.start()

# ---------------------------------------------------------------
# Video Capture & Detection Optimization (tidak berubah)
# ---------------------------------------------------------------
class VideoCaptureThread:
    def __init__(self, src, cam_id):
        self.cam_id = cam_id
        self.src = src
        self.cap = cv2.VideoCapture(src)
        self.frame_queue = queue.Queue(maxsize=2)
        self.stopped = False
        self.target_res = CAMERA_SETTINGS["target_resolution"]
        self.skip_frames = CAMERA_SETTINGS["skip_frames"]
        self.frame_counter = 0
        self.fps_counter = 0
        self.fps_timer = time.time()
        self.fps = 0.0

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_res[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_res[1])

        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                print(f"Reconnecting to {self.cam_id} RTSP stream...")
                self.cap = cv2.VideoCapture(self.src)
                time.sleep(CAMERA_SETTINGS["reconnect_timeout"])
                continue

            ret, frame = self.cap.read()
            if not ret:
                print(f"Failed to get frame from {self.cam_id} RTSP.")
                time.sleep(0.5)
                continue

            self.frame_counter += 1
            if self.frame_counter % self.skip_frames != 0:
                continue

            frame = cv2.resize(frame, self.target_res)
            self.fps_counter += 1
            current_time = time.time()
            if current_time - self.fps_timer > 1.0:
                self.fps = self.fps_counter / (current_time - self.fps_timer)
                frame_rates[self.cam_id] = self.fps
                self.fps_counter = 0
                self.fps_timer = current_time

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.frame_queue.put(frame, block=False)
            except queue.Full:
                pass

        if self.cap.isOpened():
            self.cap.release()

    def read(self):
        try:
            return self.frame_queue.get(timeout=0.5)
        except queue.Empty:
            return None

    def stop(self):
        self.stopped = True

def run_detection(frame, model):
    results = model(frame, conf=0.4, iou=0.45, classes=[0,1,2,3,5,6], device='cpu')
    return results[0] if results and len(results) > 0 else None

# ---------------------------------------------------------------
# Detection Loop dengan Deep SORT
# ---------------------------------------------------------------
def detection_loop(cam_id, rtsp_link):
    if cam_id not in counts_per_camera:
        counts_per_camera[cam_id] = {cls: 0 for cls in TARGET_CLASSES}

    if cam_id not in deep_sort_trackers:
        deep_sort_trackers[cam_id] = DeepSort(max_age=DEEPSORT_MAX_AGE,
                                              n_init=DEEPSORT_N_INIT,
                                              embedder="mobilenet",
                                              half=True,
                                              max_cosine_distance=DEEPSORT_MAX_COSINE_DISTANCE,
                                              nn_budget=DEEPSORT_NN_BUDGET)

    cap_thread = VideoCaptureThread(rtsp_link, cam_id)
    capture_threads[cam_id] = cap_thread
    detection_future = None
    last_detection_time = time.time()

    while True:
        frame = cap_thread.read()
        if frame is None:
            time.sleep(0.01)
            continue

        poly_data = polygons.get(cam_id, None)
        pts = None
        if poly_data and "points" in poly_data and poly_data.get("canvasWidth") and poly_data.get("canvasHeight"):
            points = poly_data["points"]
            canvas_w = float(poly_data["canvasWidth"])
            canvas_h = float(poly_data["canvasHeight"])
            frame_h, frame_w = frame.shape[:2]
            scale_x = frame_w / canvas_w
            scale_y = frame_h / canvas_h
            scaled_points = [(int(pt[0] * scale_x), int(pt[1] * scale_y)) for pt in points]
            pts = np.array(scaled_points, np.int32).reshape((-1, 1, 2))
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color=(0, 0, 255))
            alpha = 0.20
            frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

        detection_results = None
        if detection_future and detection_future.done():
            try:
                detection_results = detection_future.result()
                last_detection_time = time.time()
            except Exception as e:
                print(f"Error in detection for camera {cam_id}: {e}")

        if detection_future is None or detection_future.done():
            with model_lock:
                detection_future = inference_executor.submit(run_detection, frame.copy(), current_model)

        detections = []
        if detection_results is not None:
            for box in detection_results.boxes:
                xyxy = box.xyxy.cpu().numpy()[0]
                conf = float(box.conf.cpu().numpy()[0])
                cls_id = int(box.cls.cpu().numpy()[0])
                class_name = current_model.names[cls_id] if hasattr(current_model, 'names') else str(cls_id)
                if conf < 0.40 or class_name not in TARGET_CLASSES:
                    continue
                bbox = list(map(int, xyxy))
                detections.append([bbox, conf, class_name])

        tracks = deep_sort_trackers[cam_id].update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb = track.to_ltrb()  # [x1, y1, x2, y2]
            refined_box = refine_bbox(ltrb, scale_factor=0.4)
            label = f"ID_{track_id}"
            cv2.rectangle(frame, (refined_box[0], refined_box[1]), (refined_box[2], refined_box[3]), (0, 255, 0), 2)
            cv2.putText(frame, label, (refined_box[0], refined_box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        fps_text = f"FPS: {frame_rates.get(cam_id, 0):.1f}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]
        ret, buffer = cv2.imencode('.jpg', frame, encode_params)
        if ret:
            latest_frames[cam_id] = buffer.tobytes()

        if time.time() - last_detection_time > 5.0:
            print(f"Detection appears stalled for camera {cam_id}, resetting...")
            if detection_future and not detection_future.done():
                try:
                    detection_future.cancel()
                except:
                    pass
            detection_future = None
            last_detection_time = time.time()

        time.sleep(0.01)

# ---------------------------------------------------------------
# Endpoints & Routing (tetap sama)
# ---------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "cameras": CAMERAS})

@app.get("/camera/{cam_id}", response_class=HTMLResponse)
async def camera_view(request: Request, cam_id: str):
    if cam_id not in CAMERAS:
        return HTMLResponse("Camera not found", status_code=404)
    camera = CAMERAS[cam_id]
    if cam_id not in detection_threads:
        rtsp_link = camera['rtsp']
        thread = threading.Thread(target=detection_loop, args=(cam_id, rtsp_link), daemon=True)
        detection_threads[cam_id] = thread
        thread.start()
    return templates.TemplateResponse("camera.html", {"request": request, "camera": camera, "cam_id": cam_id})

@app.get("/data", response_class=HTMLResponse)
async def data_view(request: Request):
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    c = conn.cursor()
    c.execute("SELECT * FROM detection_counts")
    all_rows = c.fetchall()
    conn.close()
    return templates.TemplateResponse("data.html", {
        "request": request,
        "cameras": CAMERAS,
        "records": all_rows
    })

@app.get("/all", response_class=HTMLResponse)
async def all_view(request: Request):
    for cam_id, camera in CAMERAS.items():
        if cam_id not in detection_threads:
            rtsp_link = camera['rtsp']
            thread = threading.Thread(target=detection_loop, args=(cam_id, rtsp_link), daemon=True)
            detection_threads[cam_id] = thread
            thread.start()

    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    c = conn.cursor()
    c.execute("SELECT * FROM detection_counts")
    all_rows = c.fetchall()
    conn.close()

    system_info = {
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "model": current_model_name
    }

    return templates.TemplateResponse("all.html", {
        "request": request,
        "cameras": CAMERAS,
        "records": all_rows,
        "current_model_name": current_model_name,
        "system_info": system_info
    })

@app.post("/set_polygon/{cam_id}")
async def set_polygon(cam_id: str, request: Request):
    data = await request.json()
    try:
        pts = data.get("points", [])
        canvasWidth = data.get("canvasWidth")
        canvasHeight = data.get("canvasHeight")
        unique_pts = []
        for pt in pts:
            coord = (int(pt["x"]), int(pt["y"]))
            if coord not in unique_pts:
                unique_pts.append(coord)
        polygons[cam_id] = {"points": unique_pts, "canvasWidth": canvasWidth, "canvasHeight": canvasHeight}
        counts_per_camera[cam_id] = {cls: 0 for cls in TARGET_CLASSES}
        return {"status": "success", "polygon": polygons[cam_id]}
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

@app.get("/get_polygon/{cam_id}")
async def get_polygon_endpoint(cam_id: str):
    poly = polygons.get(cam_id, {})
    return {"polygon": poly}

@app.post("/delete_polygon/{cam_id}")
async def delete_polygon(cam_id: str):
    if cam_id in polygons:
        polygons.pop(cam_id)
    return {"status": "success", "message": "Polygon deleted"}

@app.get("/get_counts/{cam_id}")
async def get_counts(cam_id: str):
    if cam_id not in counts_per_camera:
        return {}
    counts = counts_per_camera[cam_id]
    total = sum(counts.values())
    percentages = {k: (v / total * 100 if total > 0 else 0) for k, v in counts.items()}
    fps = frame_rates.get(cam_id, 0)
    return {
        "counts": counts,
        "percentages": percentages,
        "fps": round(fps, 1)
    }

@app.get("/export_excel")
async def export_excel():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    df = pd.read_sql_query("SELECT * FROM detection_counts", conn)
    conn.close()
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='DetectionCounts')
    output.seek(0)
    return StreamingResponse(output,
                             media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             headers={"Content-Disposition": "attachment; filename=detection_counts.xlsx"})

@app.post("/reset_data")
async def reset_data():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'detection_counts.db'))
    c = conn.cursor()
    c.execute("DELETE FROM detection_counts")
    conn.commit()
    conn.close()
    for cam_id in CAMERAS:
        counts_per_camera[cam_id] = {cls: 0 for cls in TARGET_CLASSES}
    return {"status": "success", "message": "Semua data telah direset."}

@app.post("/switch_model")
async def switch_model(request: Request):
    data = await request.json()
    model = data.get("model")
    global current_model, current_model_name
    if model not in available_models:
        return JSONResponse(status_code=400, content={"message": "Model tidak tersedia.", "status": "failed"})
    try:
        new_model = load_optimized_model(available_models[model])
        if not hasattr(new_model, 'names'):
            raise Exception("Model tidak memiliki atribut 'names'.")
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"Gagal mengganti model: {str(e)}", "status": "failed"})
    with model_lock:
        current_model = new_model
        current_model_name = model
    return {"message": f"Model berhasil diganti ke {model}.", "status": "success"}

@app.post("/next_camera")
async def next_camera(request: Request):
    data = await request.json()
    current = data.get("current")
    cam_ids = list(CAMERAS.keys())
    if current not in cam_ids:
        return JSONResponse(status_code=400, content={"message": "Current camera not found."})
    idx = cam_ids.index(current)
    next_idx = (idx + 1) % len(cam_ids)
    next_cam = cam_ids[next_idx]
    return {"id": next_cam, "name": CAMERAS[next_cam]["name"]}

@app.post("/prev_camera")
async def prev_camera(request: Request):
    data = await request.json()
    current = data.get("current")
    cam_ids = list(CAMERAS.keys())
    if current not in cam_ids:
        return JSONResponse(status_code=400, content={"message": "Current camera not found."})
    idx = cam_ids.index(current)
    prev_idx = (idx - 1) % len(cam_ids)
    prev_cam = cam_ids[prev_idx]
    return {"id": prev_cam, "name": CAMERAS[prev_cam]["name"]}

@app.get("/video_feed/{cam_id}")
def video_feed(cam_id: str):
    def frame_generator():
        while True:
            frame_bytes = latest_frames.get(cam_id, None)
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.05)
    return StreamingResponse(frame_generator(), media_type='multipart/x-mixed-replace; boundary=frame')

@app.websocket("/ws/video_feed/{cam_id}")
async def websocket_video_feed(websocket: WebSocket, cam_id: str):
    await websocket.accept()
    try:
        last_send_time = 0
        min_interval = 0.1
        while True:
            if cam_id in latest_frames:
                current_time = time.time()
                if current_time - last_send_time >= min_interval:
                    await websocket.send_bytes(latest_frames[cam_id])
                    last_send_time = current_time
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for camera {cam_id}")

@app.get("/system_status")
async def system_status():
    status = {
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "camera_fps": frame_rates,
        "current_model": current_model_name
    }
    return status

@app.on_event("startup")
async def setup_templates():
    if not os.path.exists(TEMPLATES_DIR):
        os.makedirs(TEMPLATES_DIR)
        print(f"Created templates directory at {TEMPLATES_DIR}")
    if not os.path.exists(STATIC_DIR):
        os.makedirs(STATIC_DIR)
        print(f"Created static directory at {STATIC_DIR}")

if __name__ == "__main__":
    import uvicorn
    try:
        import psutil
        p = psutil.Process(os.getpid())
        p.nice(psutil.HIGH_PRIORITY_CLASS if os.name == 'nt' else -10)
    except:
        print("Could not set process priority")
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=False, workers=1)
