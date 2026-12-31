# FallGuard AI — Kế hoạch Triển khai Chi tiết

> **Hệ thống giám sát thông minh phát hiện té ngã theo thời gian thực bằng AI & Computer Vision**
> Định vị: Dự án cá nhân chuẩn production để đưa vào CV ứng tuyển **AI Engineer Intern**.

| Hạng mục | Giá trị |
| :--- | :--- |
| Phần cứng phát triển | HP Victus 15 — Ryzen 5 7535HS, AMD Radeon RX 6550M (không có NVIDIA/CUDA) |
| Hệ điều hành | Windows 11 + Docker Desktop (WSL2) |
| Thời lượng dự kiến | ~8 tuần, 12–15 giờ/tuần |
| Đầu ra cuối cùng | Repo GitHub + `docker compose up` chạy trọn bộ + README có bảng Ablation, benchmark, GIF/video demo |

---

## Mục lục

1. [Tóm tắt các quyết định thiết kế đã chốt](#1-tóm-tắt-các-quyết-định-thiết-kế-đã-chốt)
2. [Phạm vi & Tiêu chí thành công](#2-phạm-vi--tiêu-chí-thành-công)
3. [Tech Stack](#3-tech-stack)
4. [Kiến trúc Runtime & Hợp đồng dữ liệu](#4-kiến-trúc-runtime--hợp-đồng-dữ-liệu)
5. [Cấu hình hệ thống](#5-cấu-hình-hệ-thống)
6. [Cấu trúc thư mục](#6-cấu-trúc-thư-mục)
7. [Giai đoạn 0 — Chuẩn bị môi trường](#7-giai-đoạn-0--chuẩn-bị-môi-trường-2–3-ngày)
8. [Giai đoạn 1 — Core MVP Real-time](#8-giai-đoạn-1--core-mvp-real-time-tuần-1–3)
9. [Giai đoạn 2 — Dữ liệu, Huấn luyện & Ablation Study](#9-giai-đoạn-2--dữ-liệu-huấn-luyện--ablation-study-tuần-4–5)
10. [Giai đoạn 3 — Auto Safe Zone, Backend API & Web Dashboard](#10-giai-đoạn-3--auto-safe-zone-backend-api--web-dashboard-tuần-6–7)
11. [Giai đoạn 4 — Docker Compose & Đóng gói Portfolio](#11-giai-đoạn-4--docker-compose--đóng-gói-portfolio-tuần-8)
12. [Chiến lược kiểm thử](#12-chiến-lược-kiểm-thử)
13. [Timeline tổng](#13-timeline-tổng)
14. [Rủi ro & Phương án giảm thiểu](#14-rủi-ro--phương-án-giảm-thiểu)
15. [Checklist phát hành & Gợi ý CV](#15-checklist-phát-hành--gợi-ý-cv)
16. [Việc cần làm ngay](#16-việc-cần-làm-ngay)

---

## 1. Tóm tắt các quyết định thiết kế đã chốt

| Nhánh thiết kế | Quyết định |
| :--- | :--- |
| Mục tiêu | Dự án portfolio cho AI Engineer Intern — cân bằng giữa chiều sâu AI và chất lượng engineering |
| Phần cứng | Laptop AMD: suy luận bằng **ONNX Runtime (CPU / DirectML)**, kiến trúc backend đa phần cứng (sẵn sàng cho CUDA) |
| Lõi thuật toán | **Hybrid**: YOLO-Pose + ByteTrack → đặc trưng động học bất biến tỷ lệ → mô hình chuỗi thời gian (BiGRU / 1D-CNN) → **State Machine 4 tầng** |
| Dữ liệu | Dataset công khai (URFD + Le2i / CAUCAFall) + video tự quay (hard-negative) + **Ablation Study** |
| Vai trò của 2 model YOLO | YOLO-Pose chạy **mỗi frame**; YOLO Detection chạy **định kỳ 30–60s** để tự nhận diện giường/sofa (**Auto Safe Zone**) + cho phép chỉnh tay |
| State Machine | `NORMAL → SUSPECTED → CONFIRMED_FALL / SELF_RECOVERED`; trong Safe Zone **siết ngưỡng** thay vì bỏ qua |
| Nguồn video | File / Webcam / RTSP có auto-reconnect; demo 1 camera, kiến trúc sẵn sàng 2–4 luồng |
| Quyền riêng tư | 3 chế độ: `Full RGB` / `Face Blur` (từ keypoints mặt) / `Skeleton-Only`, xử lý hoàn toàn cục bộ |
| Cảnh báo | Telegram Bot **2 chiều**: ảnh tức thì + clip 5s trước/5s sau (Ring Buffer), nút **Xác nhận / Báo nhầm** (Human-in-the-loop), nhắc lại, báo mất camera, `/status`, `/snapshot` |
| Giám sát từ xa | **FastAPI** backend + **Next.js/React** frontend (2 service), truy cập từ xa qua Tailscale / Cloudflare Tunnel |
| Engineering | **Docker Compose** chạy bằng 1 lệnh (các hạng mục MLOps khác là tùy chọn) |

---

## 2. Phạm vi & Tiêu chí thành công

### 2.1. Trong phạm vi (In-scope)
- Phát hiện & theo dõi nhiều người trong 1 khung hình, mỗi người có lịch sử chuyển động riêng.
- Phát hiện té ngã dựa trên **diễn biến tư thế theo thời gian**, không chỉ trạng thái "đang nằm".
- Xử lý các tình huống dễ nhầm: ngồi bệt, cúi nhặt đồ, nằm lên giường/sofa, tập thể dục.
- Phát hiện cả **ngã chậm** (trượt khỏi ghế, khuỵu gối) thông qua nhánh "nằm bất động kéo dài ngoài Safe Zone".
- Cảnh báo Telegram 2 chiều, lưu lịch sử sự kiện, Web Dashboard giám sát realtime.
- Đánh giá định lượng có kỷ luật (chia dữ liệu theo video/cảnh/đối tượng) + benchmark tốc độ suy luận.

### 2.2. Ngoài phạm vi (Out-of-scope cho v1)
- Ứng dụng mobile native (dùng Telegram + web responsive thay thế).
- Grid quản lý >4 camera, phân quyền nhiều người dùng, triển khai cloud.
- Camera hồng ngoại chuyên dụng / triển khai trên Jetson (ghi vào "Hướng phát triển").
- Chứng nhận y tế — hệ thống chỉ mang tính **hỗ trợ**, không thay thế người chăm sóc.

### 2.3. Chỉ số mục tiêu (KPIs)

> [!NOTE]
> Đây là **mục tiêu định hướng**; số liệu thực tế được đo ở Giai đoạn 2 và ghi trung thực vào README (kể cả khi chưa đạt).

| Chỉ số | Mục tiêu | Cách đo |
| :--- | :--- | :--- |
| Event Recall (tập test) | ≥ 90% | Số cú ngã GT được phát hiện / tổng số cú ngã |
| Event Precision (tập test) | ≥ 85% | TP / (TP + FP) ở mức sự kiện |
| False Alarm Rate | ≤ 1 lần / 8 giờ video sinh hoạt | FP / tổng số giờ video ADL + video tự quay |
| Độ trễ cảnh báo | ≤ 8s từ lúc bắt đầu ngã đến khi điện thoại nhận ảnh | `telegram_sent_ts − onset_ts` (median, p90) |
| Throughput | ≥ 15 FPS end-to-end, 1 camera, 1–2 người | Log FPS trung bình khi chạy 10 phút |
| Ổn định | Chạy liên tục 2 giờ không crash, RAM không tăng dần | Soak test + theo dõi RAM |

---

## 3. Tech Stack

| Lớp | Công nghệ | Ghi chú |
| :--- | :--- | :--- |
| Ngôn ngữ | Python 3.11 | Tương thích tốt nhất với ultralytics, onnxruntime, torch |
| Pose + Tracking | `ultralytics` (YOLO11n-pose / YOLOv8n-pose), ByteTrack | `model.track(persist=True, tracker="bytetrack.yaml")` |
| Object Detection | `ultralytics` YOLO11n (COCO: `chair=56`, `couch=57`, `bed=59`) | Chạy định kỳ ở thread riêng |
| Xử lý ảnh / video | `opencv-python`, `imageio-ffmpeg` | Clip H.264 để Telegram phát được trực tiếp |
| Deep Learning | `torch` (CPU), `onnx`, `onnxruntime` / `onnxruntime-directml` | DirectML chỉ dùng khi chạy native Windows |
| Cấu hình | `pydantic-settings`, `PyYAML`, `.env` | Validate config ngay khi khởi động |
| Backend | `fastapi`, `uvicorn`, WebSocket, MJPEG | Chạy chung process với các camera worker |
| Lưu trữ | SQLite + `sqlmodel` | File `data/fallguard.db`, clip/npz lưu trên đĩa |
| Cảnh báo | `python-telegram-bot` v21 (async, JobQueue) | Inline keyboard + callback |
| Frontend | Next.js (App Router) + React + TypeScript + TailwindCSS + Recharts | Build `output: "standalone"` cho Docker |
| Kiểm thử | `pytest`, `pytest-asyncio`, FastAPI `TestClient` | |
| Đóng gói | Docker, Docker Compose | Image backend dùng ONNX CPU |
| Truy cập từ xa | Tailscale (khuyến nghị) / Cloudflare Tunnel | Không cần mở port router |

---

## 4. Kiến trúc Runtime & Hợp đồng dữ liệu

### 4.1. Mô hình xử lý đồng thời

```mermaid
flowchart LR
    subgraph PerCamera["Mỗi camera (thread riêng)"]
        CAP["CaptureThread<br/>đọc frame + reconnect"] --> SLOT["Latest-Frame Slot<br/>(bỏ frame cũ khi quá tải)"]
        CAP --> RB["RingBuffer<br/>(JPEG, 10-12s)"]
        SLOT --> WRK["InferenceWorker<br/>Pose+Track → Features → Scorer → SM → Render"]
    end
    CTX["ContextDetector thread<br/>(YOLO Detection mỗi 45s)"] --> ZS["SafeZoneStore"]
    ZS --> WRK
    WRK --> BUS["EventBus<br/>(thread-safe queue)"]
    WRK --> FRM["Rendered Frame + Telemetry<br/>(shared state)"]
    BUS --> ALR["AlertService<br/>(asyncio + Telegram)"]
    BUS --> DBW["DB Writer<br/>(SQLite)"]
    RB --> CLIP["ClipWriter thread<br/>(H.264 MP4)"]
    CLIP --> ALR
    FRM --> API["FastAPI<br/>MJPEG + WebSocket"]
```

**Nguyên tắc:**
- **Capture tách khỏi Inference:** capture luôn đọc frame mới nhất; nếu inference chậm thì bỏ frame cũ (tránh tích độ trễ — lỗi kinh điển của hệ thống realtime).
- **Timestamp thật cho mọi frame** (`time.monotonic()`): vận tốc tính theo `Δt` thật nên không sai khi FPS dao động.
- **Phần đồng bộ (OpenCV, YOLO) chạy trong thread**, phần bất đồng bộ (FastAPI, Telegram) chạy trong event loop asyncio; cầu nối bằng `asyncio.run_coroutine_threadsafe` / `loop.call_soon_threadsafe`.
- **Mỗi camera độc lập** → mở rộng 2–4 luồng chỉ bằng cách thêm vào config.

### 4.2. Hợp đồng dữ liệu (Data Contracts)

```python
@dataclass
class FramePacket:
    camera_id: str
    frame_idx: int
    ts: float                 # time.monotonic() (giây)
    image: np.ndarray         # BGR, HxWx3

@dataclass
class PersonObs:
    track_id: int
    bbox: np.ndarray          # [4] xyxy (pixel)
    keypoints: np.ndarray     # [17, 3] (x, y, conf) theo thứ tự COCO
    score: float

@dataclass
class TrackSnapshot:          # gửi cho telemetry / UI
    track_id: int
    state: Literal["NORMAL", "SUSPECTED", "CONFIRMED_FALL", "SELF_RECOVERED"]
    p_fall: float
    torso_angle_deg: float
    v_hip: float              # đơn vị H_ref / giây
    in_safe_zone: bool

@dataclass
class FallEvent:
    event_id: str             # uuid4
    camera_id: str
    track_id: int
    type: Literal["confirmed_fall", "prolonged_lying", "self_recovered"]
    onset_ts: float
    confirmed_ts: float
    peak_p_fall: float
    in_safe_zone: bool
    snapshot_path: str
    clip_path: str | None     # được điền sau khi ClipWriter xong
    keypoints_path: str       # .npz cửa sổ keypoints → phục vụ HITL / retrain
```

### 4.3. Interface chiến lược (Strategy Pattern) — chìa khóa cho Ablation Study

```python
class FallScorer(Protocol):
    def score(self, window: np.ndarray, mask: np.ndarray) -> float: ...   # trả về p_fall ∈ [0, 1]

# Các triển khai:
# StaticRuleScorer     → Ablation A (tỷ lệ bbox + góc nằm ngang, không thời gian)
# KinematicRuleScorer  → Ablation B (vận tốc rơi + Δgóc + co chiều cao)
# TemporalModelScorer  → Ablation C/D (BiGRU / 1D-CNN qua ONNX hoặc PyTorch)
```

Cùng một pipeline, chỉ đổi `scorer.type` và bật/tắt `state_machine` / `safe_zone` trong YAML là có đủ 4 cấu hình A/B/C/D để so sánh.

---

## 5. Cấu hình hệ thống

### 5.1. `configs/default.yaml`

```yaml
app:
  data_dir: ./data
  log_level: INFO

cameras:
  - id: cam0
    name: "Phòng khách"
    source: "samples/demo_fall.mp4"   # 0 = webcam | rtsp://user:pass@ip:554/stream
    target_fps: 15
    loop: true                         # chỉ áp dụng cho file video
    privacy_mode: face_blur            # full | face_blur | skeleton
    reconnect: { initial_delay_s: 1, max_delay_s: 30, offline_alert_after_s: 60 }

pose:
  model: models/yolo11n-pose.onnx
  backend: ultralytics                 # ultralytics | ort_directml
  imgsz: 640
  conf: 0.4
  tracker: bytetrack.yaml
  track_ttl_s: 3.0                     # giữ state của track bị mất tạm thời

context:
  enabled: true
  model: models/yolo11n.pt
  interval_s: 45
  classes: [bed, couch]
  min_consecutive_hits: 2              # chỉ nhận vùng ổn định qua ≥2 lần quét

features:
  window_size: 30                      # 30 mẫu
  resample_hz: 15                      # ≈ 2 giây
  href_ema_alpha: 0.05
  upright_angle_deg: 20

scorer:
  type: hybrid                         # static | kinematic | temporal | hybrid
  temporal_model: models/fall_bigru.onnx

state_machine:
  th_enter: 0.60                       # ngưỡng vào SUSPECTED (hiệu chỉnh trên tập val)
  th_safe: 0.85                        # ngưỡng trong Safe Zone (chặt hơn)
  v_sudden: 1.2                        # H_ref/s — yêu cầu rơi đột ngột trong Safe Zone
  confirm_window_s: 4.0                # 3–5s theo dõi sau cú ngã
  immobile_energy_th: 0.02
  recover_angle_deg: 35
  recover_height_ratio: 0.7
  recover_hold_s: 1.5
  prolonged_lying_s: 20                # nhánh phát hiện ngã chậm (ngoài Safe Zone)
  reassoc_radius: 0.5                  # bán kính (theo H_ref) gắn lại ID sau ID-switch
  cooldown_s: 60

alerting:
  telegram:
    enabled: true
    escalate_after_s: 60
    max_escalations: 3
    notify_self_recovered: true
  clip: { pre_s: 5, post_s: 5, fps: 15, max_width: 640 }

storage:
  db_url: sqlite:///data/fallguard.db
  save_event_keypoints: true
  retention_days: 30
```

### 5.2. `.env` (không commit — chỉ commit `.env.example`)

```dotenv
TELEGRAM_BOT_TOKEN=123456:ABC...
TELEGRAM_CHAT_IDS=111111111,222222222   # whitelist người được nhận cảnh báo / điều khiển bot
API_TOKEN=change-me                     # token đơn giản bảo vệ REST API
```

---

## 6. Cấu trúc thư mục

```text
fallguard-ai/
├── FallGuardAI_Plan.md
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore                       # data/, models/*.pt, *.onnx (trừ bản nhỏ), datasets/, .env
├── configs/
│   ├── default.yaml
│   └── ablation/{A_static,B_kinematic,C_temporal,D_hybrid}.yaml
├── models/                          # trọng số (tải bằng script, không commit file lớn)
├── samples/                         # 2–3 video demo ngắn tự quay
├── scripts/
│   ├── download_models.py
│   ├── benchmark_inference.py       # PyTorch vs ONNX CPU vs ONNX DirectML
│   └── get_telegram_chat_id.py
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                  # FastAPI + lifespan (khởi động CameraManager, Bot)
│   │   ├── run.py                   # CLI chạy pipeline không cần web: --source --show
│   │   ├── config.py
│   │   ├── schemas.py               # dataclasses ở mục 4.2
│   │   ├── manager.py               # CameraManager: quản lý N pipeline
│   │   ├── ingestion/{video_source.py, ring_buffer.py, clip_writer.py}
│   │   ├── vision/{pose_tracker.py, ort_pose_backend.py, context_detector.py, privacy.py, overlay.py}
│   │   ├── core/{features.py, scorers.py, temporal_model.py, state_machine.py, safe_zone.py}
│   │   ├── alerting/{telegram_bot.py, alert_service.py, dry_run.py}
│   │   ├── storage/{database.py, models.py, hitl_exporter.py}
│   │   └── api/{routes_cameras.py, routes_events.py, streaming.py, deps.py}
│   └── tests/
├── training/
│   ├── requirements.txt
│   ├── extract_keypoints.py
│   ├── label_tool.py                # tool OpenCV gán nhãn onset/end cho video tự quay
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── export_onnx.py
│   ├── evaluate_ablation.py
│   └── reports/                     # PR curve, confusion matrix, bảng kết quả .md/.csv
├── datasets/                        # (gitignored) raw/ + keypoints/ + splits.json
├── data/                            # (gitignored) db, clips, snapshots, hitl/
└── frontend/
    ├── Dockerfile
    ├── next.config.ts
    └── src/{app/, components/, lib/}
```

---

## 7. Giai đoạn 0 — Chuẩn bị môi trường (2–3 ngày)

### Công việc
- [ ] Cài **Python 3.11**, **Git**, **Node.js 20 LTS**, **Docker Desktop (WSL2)**.
- [ ] Khởi tạo repo Git + `.gitignore` + `.env.example` + `README.md` khung.
- [ ] Tạo virtualenv và cài thư viện backend.
- [ ] Tải `yolo11n-pose.pt`, `yolo11n.pt`; export bản ONNX của pose model.
- [ ] Chạy thử YOLO-Pose + ByteTrack trên webcam, ghi lại FPS ban đầu (baseline).
- [ ] Tạo Telegram Bot qua `@BotFather`, lấy `chat_id` bằng `scripts/get_telegram_chat_id.py`.
- [ ] Chuẩn bị 2–3 video test ngắn (tự quay hoặc lấy từ URFD) vào `samples/`.

### Lệnh tham khảo (PowerShell)

```powershell
cd C:\Users\Admin\.gemini\antigravity\scratch\fallguard-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install ultralytics opencv-python onnx onnxruntime-directml imageio-ffmpeg `
            fastapi "uvicorn[standard]" pydantic-settings pyyaml sqlmodel `
            "python-telegram-bot[job-queue]" pytest pytest-asyncio httpx
yolo export model=yolo11n-pose.pt format=onnx imgsz=640 opset=17
yolo pose track model=yolo11n-pose.pt source=0 show=True tracker=bytetrack.yaml
```

> [!WARNING]
> `onnxruntime` và `onnxruntime-directml` **không cài chung** trong một môi trường. Dùng bản `-directml` trên máy Windows, còn Docker image dùng `onnxruntime` (CPU).

### Definition of Done
- Webcam hiển thị khung xương + ID ổn định; FPS baseline được ghi vào `docs/notes.md`.
- Bot Telegram gửi được tin nhắn "Hello" đến điện thoại từ script Python.

---

## 8. Giai đoạn 1 — Core MVP Real-time (Tuần 1–3)

**Mục tiêu:** Chạy `python -m app.run --source samples/demo_fall.mp4 --show` → hiển thị khung xương/trạng thái và **điện thoại nhận ảnh + clip cảnh báo thật**, bấm nút trên Telegram cập nhật được DB. Ở giai đoạn này scorer dùng **luật động học** (chưa cần model DL).

### 8.1. Ingestion — `video_source.py`
- [ ] Class `VideoSource` thống nhất 3 loại nguồn (file / chỉ số webcam / URL RTSP).
- [ ] File video: phát theo nhịp thời gian thực (`target_fps`) để mô phỏng camera, tùy chọn `loop`.
- [ ] RTSP/Webcam: tự kết nối lại với **exponential backoff** (1s → 2s → … → 30s).
- [ ] Trạng thái `ONLINE / RECONNECTING / OFFLINE`; phát sự kiện `camera_offline` nếu mất > `offline_alert_after_s`.
- [ ] RTSP: đặt `CAP_PROP_BUFFERSIZE=1` + capture thread riêng để không bị trễ tích lũy.

### 8.2. Ring Buffer & Clip — `ring_buffer.py`, `clip_writer.py`
- [ ] `deque` lưu `(ts, jpeg_bytes)` trong ~12s (nén JPEG chất lượng 80 → chỉ ~5–10 MB RAM/camera).
- [ ] `request_clip(t_center, pre_s, post_s)`: ghi nhận yêu cầu, đợi đủ `post_s` giây rồi trích frame.
- [ ] `ClipWriter` chạy thread nền, encode **H.264 (libx264 qua imageio-ffmpeg)**, áp đúng chế độ Privacy hiện hành trước khi ghi.
- [ ] Callback khi clip xong → AlertService gửi video.

### 8.3. Pose & Tracking — `pose_tracker.py`
- [ ] Bọc `ultralytics` YOLO-Pose + ByteTrack, trả về `list[PersonObs]` mỗi frame.
- [ ] Lọc người có độ tin cậy thấp / bbox quá nhỏ.
- [ ] Interface `PoseBackend` để Giai đoạn 2 thêm `OrtDirectMLBackend` (tiền xử lý letterbox + hậu xử lý NMS tự viết + `BYTETracker` dùng riêng).

### 8.4. Feature Extractor — `features.py`
- [ ] Mỗi `track_id` có lịch sử riêng (`deque`), xóa sau `track_ttl_s` nếu không xuất hiện lại.
- [ ] Ước lượng **`H_ref`** bằng EMA khi người ở tư thế thẳng đứng (góc thân < 20° và đủ keypoints hông/vai/cổ chân); khởi tạo bằng chiều cao bbox nếu chưa có.
- [ ] **Resample về 15 Hz** theo timestamp (nội suy tuyến tính) để model không phụ thuộc FPS camera.
- [ ] Tính vector đặc trưng mỗi bước (~60 chiều):

| Nhóm đặc trưng | Số chiều | Công thức / Ý nghĩa |
| :--- | :---: | :--- |
| Keypoints chuẩn hóa | 34 | $(p_i - p_{\text{hip}}) / H_{\text{ref}}$ — bất biến vị trí & khoảng cách |
| Mask độ tin cậy | 17 | $c_i$ — nhận biết bị che khuất |
| Góc thân & vận tốc góc | 2 | $\theta$ (vai-hông so với phương đứng), $\dot\theta$ |
| Vận tốc / gia tốc dọc | 3 | $v_{y,\text{hip}}$, $v_{y,\text{head}}$, $a_{y,\text{hip}}$ (đơn vị $H_{\text{ref}}/s$) |
| Hình học bbox | 2 | $w/h$, $h / H_{\text{ref}}$ |
| Năng lượng chuyển động | 1 | Dịch chuyển trung bình keypoints trong 0.5s |
| Ngữ cảnh Safe Zone | 1 | Tỷ lệ giao giữa thân người và vùng giường/sofa |

- [ ] Xử lý keypoint thiếu: forward-fill tối đa 5 bước + đặt mask = 0.

### 8.5. Scorer tạm thời — `scorers.py`
- [ ] `StaticRuleScorer`: tỷ lệ bbox > 1.2 và góc thân > 60°.
- [ ] `KinematicRuleScorer`: $p = \sigma(w_1 \max v_{y,\text{hip}} + w_2 \Delta\theta + w_3 (1 - h/H_{\text{ref}}) - b)$ trong cửa sổ 1–2s; trọng số chỉnh tay trên vài video mẫu.

### 8.6. State Machine 4 tầng — `state_machine.py`

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> SUSPECTED: "p_fall > th_enter (ngoài Safe Zone) / p_fall > th_safe VÀ v_drop > v_sudden (trong Safe Zone)"
    NORMAL --> CONFIRMED_FALL: "Nằm thấp + bất động > prolonged_lying_s ngoài Safe Zone (ngã chậm)"
    SUSPECTED --> SELF_RECOVERED: "Góc thân < 35° VÀ h > 0.7 H_ref liên tục 1.5s"
    SUSPECTED --> CONFIRMED_FALL: "Hết confirm_window_s vẫn nằm thấp / bất động"
    SUSPECTED --> NORMAL: "Tín hiệu giả (không thấy tư thế thấp sau cú rơi)"
    SELF_RECOVERED --> NORMAL: "Ghi log + báo mức nhẹ (tùy chọn)"
    CONFIRMED_FALL --> NORMAL: "Đứng dậy hẳn hoặc người thân xác nhận, sau cooldown"
```

- [ ] Một State Machine cho mỗi `track_id`, thuần Python, **không phụ thuộc OpenCV/YOLO** → unit test dễ dàng.
- [ ] **Chống ID-switch sau khi ngã** (ByteTrack hay đổi ID khi người đổi từ đứng sang nằm): track mới xuất hiện trong bán kính `reassoc_radius × H_ref` quanh vị trí cuối của một track đang `SUSPECTED` → kế thừa state.
- [ ] Track biến mất khi đang `SUSPECTED` (khuất sau giường) → giữ state đến `track_ttl_s`, sau đó nâng lên `CONFIRMED_FALL` nếu biến mất ngay sau một cú rơi mạnh.
- [ ] Cooldown theo camera + track để không gửi trùng.

### 8.7. Privacy & Overlay — `privacy.py`, `overlay.py`
- [ ] `face_blur`: lấy bbox từ 5 keypoints mặt (mũi, 2 mắt, 2 tai) có conf > 0.3, nới rộng 1.6×, pixelate/Gaussian blur; fallback dùng 1/6 phía trên bbox người nếu thiếu keypoints.
- [ ] `skeleton`: nền đen + khung xương + đa giác Safe Zone dạng khung dây.
- [ ] Overlay: ID, trạng thái (màu: xanh/vàng/đỏ/xanh dương), `p_fall`, FPS, trạng thái camera.

### 8.8. Telegram Bot & AlertService — `telegram_bot.py`, `alert_service.py`
- [ ] `python-telegram-bot` v21 `Application` chạy trong event loop chung với FastAPI.
- [ ] Khi `CONFIRMED_FALL`: gửi **ảnh snapshot ngay** + caption (camera, thời gian, ID, `p_fall`, Safe Zone?) + inline keyboard `[✅ Xác nhận sự cố] [❌ Báo nhầm]`; sau đó gửi **clip** khi ClipWriter xong (reply vào tin nhắn ảnh).
- [ ] `callback_data = "confirm:<event_id>"` / `"false:<event_id>"` → cập nhật DB, sửa tin nhắn hiển thị người đã xử lý, dừng nhắc lại.
- [ ] **Escalation** bằng `JobQueue`: chưa phản hồi sau `escalate_after_s` → nhắc lại (tối đa `max_escalations`).
- [ ] `SELF_RECOVERED`: tin nhắn mức nhẹ, không có nút (tùy cấu hình).
- [ ] Lệnh: `/status`, `/snapshot [cam]`, `/privacy <full|blur|skeleton>`, `/mute <phút>`.
- [ ] **Whitelist `chat_id`**: bỏ qua mọi lệnh/callback từ người lạ.
- [ ] **Dry-run mode** khi không có token: ghi cảnh báo ra log + lưu file vào `data/dry_run/`.

### 8.9. Lưu trữ tối thiểu — `storage/`
- [ ] Bảng `events` (id, camera, track, type, onset_ts, confirmed_ts, peak_p_fall, in_safe_zone, snapshot, clip, keypoints, feedback_status, feedback_by, feedback_at).
- [ ] Lưu cửa sổ keypoints `.npz` cho mỗi sự kiện; khi bấm **Báo nhầm** → copy sang `data/hitl/false_alarms/` để retrain.

### 8.10. CLI Runner — `run.py`
- [ ] `python -m app.run --config configs/default.yaml --source <path|0|rtsp> --show --privacy skeleton`
- [ ] Phím tắt cửa sổ OpenCV: `q` thoát, `p` đổi privacy, `s` chụp snapshot.

### Definition of Done — Giai đoạn 1
- [ ] Video có cảnh ngã → **đúng 1** cảnh báo Telegram (ảnh + clip phát được trên điện thoại).
- [ ] Video ngồi xuống / cúi nhặt đồ / nằm lên giường → **không** có cảnh báo `CONFIRMED_FALL`.
- [ ] Ngã rồi tự đứng dậy → sự kiện `SELF_RECOVERED`.
- [ ] Rút webcam / tắt RTSP → nhận tin "Camera mất kết nối", cắm lại tự phục hồi.
- [ ] Unit test cho features, state machine, ring buffer, privacy đều pass.

---

## 9. Giai đoạn 2 — Dữ liệu, Huấn luyện & Ablation Study (Tuần 4–5)

**Mục tiêu:** Huấn luyện mô hình chuỗi thời gian, tích hợp vào pipeline (Hybrid), và tạo **bảng Ablation + benchmark** có số liệu thật cho README/CV.

### 9.1. Thu thập dữ liệu
- [ ] **URFD** (~70 chuỗi: 30 ngã + 40 sinh hoạt, có nhãn từng frame cho các chuỗi ngã).
- [ ] **Le2i** (nhiều bối cảnh Home / Coffee room / Office / Lecture room, có nhãn frame bắt đầu/kết thúc ngã) — nếu link gốc hỏng, dùng bản mirror trên Kaggle.
- [ ] **CAUCAFall** (nhiều đối tượng, mỗi người có cả kịch bản ngã và sinh hoạt) — dùng làm tập **cross-dataset test**.
- [ ] **Video tự quay** (15–20 video) theo danh sách kịch bản ở 9.8.

> [!CAUTION]
> Dataset chỉ dùng cho mục đích nghiên cứu: **không commit video gốc lên GitHub**, chỉ ghi hướng dẫn tải + trích dẫn nguồn trong README. Video tự quay có người khác xuất hiện phải được sự đồng ý của họ.

### 9.2. Trích xuất keypoints — `extract_keypoints.py`
- [ ] Chạy YOLO-Pose + ByteTrack **1 lần** cho toàn bộ video, cache ra `datasets/keypoints/<dataset>/<video_id>.npz`: `keypoints [F,17,3]`, `bbox [F,4]`, `ts [F]`, `fps`, `track_ids`, `labels [F]`.
- [ ] Chọn **đối tượng chính** (track xuất hiện lâu nhất / gần vùng ngã) cho video có nhiều người.
- [ ] Ghi `manifest.csv`: dataset, video_id, scene, subject, camera_view, có ngã không, onset, end, duration.

### 9.3. Chuẩn hóa nhãn
- [ ] Nhãn frame thống nhất: `0 = sinh hoạt`, `1 = đang ngã (falling)`, `2 = nằm sau ngã (post-fall)`.
- [ ] Dataset chỉ có nhãn mức video → gán onset/end bằng `label_tool.py` (OpenCV, phím tắt tua frame).
- [ ] **Quy tắc nhãn cửa sổ:** cửa sổ 30 bước là **dương** nếu chứa thời điểm onset trong **nửa sau** cửa sổ hoặc ≥ 30% số bước thuộc pha `falling`; cửa sổ chỉ chứa pha `post-fall` đứng yên được gán **âm** (để model học *chuyển động rơi*, còn việc "nằm bất động" do State Machine xử lý).

### 9.4. Chia tập chống rò rỉ dữ liệu
- [ ] Chia ở cấp **video / cảnh / đối tượng** — mọi cửa sổ của cùng một video chỉ nằm trong một tập.
- [ ] Đề xuất:

| Tập | Nguồn |
| :--- | :--- |
| Train | URFD (phần lớn) + Le2i Home, Coffee room |
| Validation | ~15% video giữ lại từ các nguồn train (dùng chọn checkpoint + hiệu chỉnh ngưỡng) |
| Test (in-domain) | Le2i Office, Lecture room |
| Test (cross-dataset) | CAUCAFall (đối tượng chưa từng thấy) |
| Test (thực tế) | Video tự quay + hard-negative |

- [ ] Lưu `datasets/splits.json` với seed cố định để tái lập kết quả.

### 9.5. Data Augmentation trên chuỗi keypoints — `dataset.py`
- [ ] Lật ngang (hoán đổi đúng cặp khớp trái/phải).
- [ ] Time-warping 0.8×–1.2× (mô phỏng ngã nhanh/chậm khác nhau).
- [ ] Nhiễu Gaussian nhỏ lên tọa độ chuẩn hóa.
- [ ] **Random keypoint dropout** (che phần thân dưới như bị giường/bàn che) + cập nhật mask.
- [ ] Xoay nhẹ ±10° quanh hông (mô phỏng góc camera khác).

### 9.6. Mô hình & Huấn luyện — `models.py`, `train.py`
- [ ] **BiGRU + Temporal Attention:** `LayerNorm → BiGRU(2 lớp, hidden=64, dropout=0.3) → Attention Pooling → Linear(1) → Sigmoid` (~100–150K tham số).
- [ ] **1D-CNN / TCN:** 3–4 khối Conv1D dilated (kernel 3, dilation 1/2/4) + Global Average Pooling.
- [ ] Loss: **Focal Loss** hoặc BCE có `pos_weight` (dữ liệu lệch lớp).
- [ ] Optimizer AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, ~40 epoch, early stopping theo **val AUC-PR**.
- [ ] Cố định seed; log metrics từng epoch ra CSV + vẽ đường loss/AUC-PR bằng matplotlib vào `training/reports/`.
- [ ] Huấn luyện trên CPU laptop (vài phút) hoặc Colab/Kaggle nếu muốn chạy nhiều thí nghiệm.

### 9.7. Hiệu chỉnh ngưỡng, Export ONNX & Tích hợp
- [ ] Vẽ PR curve trên tập val; chọn `th_enter` tối đa Recall với Precision ≥ mục tiêu; ghi vào config.
- [ ] `export_onnx.py` (opset 17, dynamic batch) + kiểm tra **parity** PyTorch vs ONNX (sai số tuyệt đối < 1e-4).
- [ ] `TemporalModelScorer` chạy ONNX Runtime, **batch tất cả track trong 1 lần gọi** mỗi frame.

### 9.8. Bộ video tự quay (hard-negative & thực tế)

> [!WARNING]
> Chỉ giả lập ngã trên **đệm dày / nệm**, có người hỗ trợ bên cạnh. Không tự ngã trên sàn cứng.

| Nhóm | Kịch bản |
| :--- | :--- |
| Ngã (dương) | Ngã về trước, ngã ngửa, ngã nghiêng, trượt khỏi ghế (ngã chậm), khuỵu gối rồi đổ xuống, ngã cạnh giường |
| Ngã + tự phục hồi | Ngã rồi đứng dậy sau 2–5 giây |
| Hard-negative | Ngồi bệt xuống sàn, cúi nhặt đồ, buộc dây giày, nằm lên giường/sofa, tập plank/chống đẩy, chơi với trẻ em/thú cưng trên sàn, nằm sàn xem điện thoại |
| Điều kiện khó | Thiếu sáng, 2 người trong khung hình, bị bàn ghế che một phần, camera đặt cao chéo 30–45° |

### 9.9. Đánh giá Ablation — `evaluate_ablation.py`
- [ ] **Mô phỏng offline toàn pipeline** từ keypoints đã cache (features → scorer → State Machine) → chạy cả tập test trong vài giây, không cần chạy lại YOLO.
- [ ] Định nghĩa chỉ số mức sự kiện:
  - **TP:** một `CONFIRMED_FALL` nằm trong `[onset − 1s, onset + 10s]` của một cú ngã GT (mỗi GT tối đa 1 TP).
  - **FP:** `CONFIRMED_FALL` không khớp cú ngã GT nào.
  - **FAR/giờ** = FP / tổng giờ video không ngã; **Latency** = `confirmed_ts − onset_ts` (median, p90).
- [ ] Chạy 4 cấu hình trong `configs/ablation/`:

| Cấu hình | Mô tả | Recall | Precision | F1 | FAR/h | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| A. Static | Luật tĩnh (bbox + góc nằm) | — | — | — | — | — |
| B. Kinematic + SM | Đặc trưng động học + State Machine | — | — | — | — | — |
| C. Temporal DL | BiGRU/1D-CNN, không SM, không Safe Zone | — | — | — | — | — |
| **D. Hybrid (đề xuất)** | **BiGRU/1D-CNN + SM + Safe Zone** | — | — | — | — | — |

- [ ] Báo cáo riêng cho từng tập test (in-domain / cross-dataset / tự quay) + **bảng phân tích lỗi**: liệt kê 5–10 trường hợp sai tiêu biểu kèm nguyên nhân.
- [ ] So sánh BiGRU vs 1D-CNN (độ chính xác, số tham số, latency/1 track).

### 9.10. Benchmark suy luận — `scripts/benchmark_inference.py`
- [ ] Đo latency (p50/p95 ms/frame) và FPS của YOLO-Pose: **PyTorch CPU vs ONNX CPU vs ONNX DirectML (RX 6550M)** ở `imgsz` 480 và 640.
- [ ] Đo FPS end-to-end của toàn pipeline với 1, 2, 4 người trong khung hình.
- [ ] Nếu `OrtDirectMLBackend` tốn quá nhiều công sức → giữ ONNX CPU làm mặc định và ghi DirectML là "hướng phát triển".

### Definition of Done — Giai đoạn 2
- [ ] Có model `fall_bigru.onnx` (và/hoặc `fall_tcn.onnx`) chạy trong pipeline realtime.
- [ ] Bảng Ablation + benchmark có số liệu thật, PR curve, phân tích lỗi lưu ở `training/reports/`.
- [ ] Toàn bộ quy trình tái lập được bằng 3 lệnh: `extract_keypoints.py` → `train.py` → `evaluate_ablation.py`.

---

## 10. Giai đoạn 3 — Auto Safe Zone, Backend API & Web Dashboard (Tuần 6–7)

### 10.1. Auto Safe Zone — `context_detector.py`, `safe_zone.py`
- [ ] Thread nền chạy YOLO11n Detection lúc khởi động + mỗi `interval_s`, chỉ lấy lớp `bed`, `couch`.
- [ ] Chỉ chấp nhận vùng **ổn định** qua ≥ 2 lần quét liên tiếp (IoU > 0.5); khi giường bị người che khuất, **giữ vùng cũ** thay vì xóa.
- [ ] Lưu tọa độ **chuẩn hóa [0,1]** (độc lập độ phân giải); phân biệt `source = auto | manual`; vùng chỉnh tay luôn được ưu tiên và có thể khóa (`locked`).

### 10.2. Cơ sở dữ liệu đầy đủ
| Bảng | Trường chính |
| :--- | :--- |
| `cameras` | id, name, source, enabled, privacy_mode, status, last_seen |
| `safe_zones` | id, camera_id, polygon (JSON), label, source, locked, updated_at |
| `events` | như 8.9 |
| `system_logs` | ts, level, camera_id, message (camera offline/online, lỗi model…) |

### 10.3. FastAPI — `main.py`, `api/`
- [ ] `lifespan`: khởi tạo DB → CameraManager (các pipeline) → Telegram Bot; tắt gọn gàng khi dừng.
- [ ] Bảo vệ API bằng header `X-API-Token` + cấu hình CORS cho frontend.

| Method | Endpoint | Chức năng |
| :--- | :--- | :--- |
| GET | `/api/health` | Health check (dùng cho Docker) |
| GET | `/api/cameras` | Danh sách camera + trạng thái + FPS |
| POST | `/api/cameras` | Thêm camera (file / webcam / RTSP) |
| PATCH | `/api/cameras/{id}` | Bật/tắt, đổi nguồn |
| PUT | `/api/cameras/{id}/privacy` | Đổi `full / face_blur / skeleton` |
| GET / PUT | `/api/cameras/{id}/safe-zones` | Xem / lưu đa giác Safe Zone |
| POST | `/api/cameras/{id}/safe-zones/redetect` | Chạy lại Auto Safe Zone ngay |
| GET | `/api/cameras/{id}/snapshot` | Ảnh hiện tại (theo chế độ privacy) |
| GET | `/api/streams/{id}/mjpeg` | Luồng video đã render overlay |
| GET | `/api/events?camera=&type=&status=&from=&to=` | Lịch sử sự kiện có lọc + phân trang |
| GET | `/api/events/{id}/clip` · `/snapshot` | Tải clip MP4 / ảnh |
| POST | `/api/events/{id}/feedback` | Gắn nhãn đúng/nhầm từ web (đồng bộ với Telegram) |
| POST | `/api/samples/upload` | Upload video test để chạy thử |
| WS | `/ws/telemetry` | Đẩy JSON ~10 Hz: FPS, latency, danh sách `TrackSnapshot`, sự kiện mới |

### 10.4. Frontend Next.js — `frontend/`
- [ ] **Trang Dashboard (`/`)**: lưới camera (1–4 ô), trạng thái online/offline, số người, sự kiện gần nhất.
- [ ] **Trang Camera (`/cameras/[id]`)**:
  - `LiveMonitor`: `<img>` MJPEG + lớp `<canvas>` vẽ Safe Zone.
  - `SafeZoneEditor`: click thêm đỉnh, kéo đỉnh, xóa vùng, phân biệt auto/manual, nút "Phát hiện lại".
  - `TelemetryChart` (Recharts): đường `p_fall(t)` và góc thân `θ(t)` trong 30s gần nhất với đường ngưỡng `th_enter` — **khung hình đẹp nhất cho video demo**.
  - `PrivacyToggle`, bảng track hiện tại (ID, trạng thái, `p_fall`).
- [ ] **Trang Sự kiện (`/events`)**: bảng lọc theo loại/trạng thái/thời gian, trình phát clip, nút gắn nhãn đúng/nhầm.
- [ ] **Trang Cài đặt (`/settings`)**: thêm camera, upload video test, xem log hệ thống.
- [ ] Dùng `rewrites` của Next.js proxy `/api/*` sang backend → tránh lỗi CORS và chỉ cần mở 1 cổng khi truy cập từ xa.
- [ ] Giao diện responsive để xem tốt trên điện thoại.

### 10.5. Truy cập từ xa
- [ ] Viết hướng dẫn **Tailscale**: cài trên laptop + điện thoại → mở `http://<tailscale-ip>:3000`.
- [ ] Phương án thay thế: `cloudflared tunnel` (kèm cảnh báo bảo mật: bật API token, không công khai link).

### Definition of Done — Giai đoạn 3
- [ ] Mở dashboard trên điện thoại (qua Tailscale) xem được video realtime + biểu đồ.
- [ ] Vẽ/sửa Safe Zone trên web → pipeline áp dụng ngay, không cần khởi động lại.
- [ ] Bấm "Báo nhầm" trên web hoặc Telegram → trạng thái đồng bộ ở cả hai nơi.
- [ ] Đổi Privacy Mode trên web → stream, snapshot và clip mới đều tuân theo.

---

## 11. Giai đoạn 4 — Docker Compose & Đóng gói Portfolio (Tuần 8)

### 11.1. Docker
- [ ] `backend/Dockerfile`: `python:3.11-slim`, `opencv-python-headless`, `onnxruntime` (CPU), ffmpeg; mount `models/`, `data/`, `configs/`, `samples/`; `HEALTHCHECK` gọi `/api/health`.
- [ ] `frontend/Dockerfile`: multi-stage (`node:20-alpine` build → runtime `standalone`).
- [ ] `docker-compose.yml`: 2 service, `env_file: .env`, `depends_on: condition: service_healthy`, volume dữ liệu bền vững, `restart: unless-stopped`.
- [ ] Mục tiêu: `docker compose up --build` → mở `http://localhost:3000` là dùng được ngay với video mẫu.

> [!IMPORTANT]
> **Giới hạn của Docker Desktop trên Windows:** container **không truy cập được webcam USB** và **không dùng được DirectML**. Vì vậy: chạy Docker với nguồn **file video hoặc RTSP** (ví dụ app *IP Webcam* trên điện thoại Android, hoặc re-stream webcam bằng MediaMTX); chế độ webcam + DirectML chạy **native** bằng `python -m app.main`. Ghi rõ cả 2 cách chạy trong README.

### 11.2. Hardening
- [ ] Soak test 2 giờ với RTSP/video loop: theo dõi RAM, số thread, FPS.
- [ ] Log rotation, tự xóa clip quá `retention_days`.
- [ ] Bắt lỗi tập trung: lỗi một camera không làm sập các camera khác hay API.

### 11.3. README chuẩn AI Engineer
- [ ] Mở đầu bằng **GIF demo** (ngã → trạng thái đổi màu → Telegram nhận cảnh báo).
- [ ] Sơ đồ kiến trúc + State Machine (Mermaid).
- [ ] Phần "Why not just detect lying people?" — giải thích lý do thiết kế temporal + State Machine.
- [ ] Bảng Ablation, benchmark phần cứng, PR curve, phân tích lỗi, **hạn chế đã biết**.
- [ ] Hướng dẫn Quick Start (Docker) + Native (webcam/DirectML) + tái lập huấn luyện.
- [ ] Mục Privacy & Ethics; trích dẫn dataset; hướng phát triển (Jetson, IR camera, multi-camera re-ID, fine-tune từ dữ liệu HITL).

### 11.4. Video demo (~2 phút)
1. Giới thiệu bài toán (10s) → 2. Dashboard + biểu đồ realtime (20s) → 3. Hard-negative: ngồi bệt, nằm giường không báo (25s) → 4. Ngã thật trên đệm → Telegram nhận ảnh + clip, bấm Xác nhận (30s) → 5. Ngã và tự đứng dậy → báo mức nhẹ (15s) → 6. Chuyển 3 chế độ Privacy (10s) → 7. Bảng Ablation & benchmark (10s).

### Definition of Done — Giai đoạn 4
- [ ] Người khác clone repo + tạo `.env` + `docker compose up` là chạy được.
- [ ] README đầy đủ, video demo đã upload (YouTube unlisted / LinkedIn), link gắn vào CV.

---

## 12. Chiến lược kiểm thử

| Cấp độ | Đối tượng | Trường hợp tiêu biểu |
| :--- | :--- | :--- |
| Unit | `features.py` | Nhân tọa độ với hệ số k hoặc tịnh tiến → đặc trưng không đổi; góc thân = 0° khi đứng, ≈ 90° khi nằm; keypoint thiếu không gây NaN |
| Unit | `state_machine.py` | Chuỗi giả lập: rơi + bất động → `CONFIRMED`; rơi + đứng dậy → `SELF_RECOVERED`; nằm chậm lên giường → `NORMAL`; ngã chậm ngoài Safe Zone + bất động 20s → `CONFIRMED (prolonged_lying)`; ID-switch sau ngã vẫn kế thừa state; cooldown chặn cảnh báo trùng |
| Unit | `ring_buffer.py` | Trích đúng khoảng thời gian, không vượt dung lượng, an toàn đa luồng |
| Unit | `privacy.py`, `safe_zone.py` | Tính đúng vùng mặt; không crash khi không có keypoint mặt; point-in-polygon, tỷ lệ giao |
| Unit | `config.py` | Config sai kiểu / thiếu trường → báo lỗi rõ ràng ngay khi khởi động |
| Integration | Pipeline | Chạy video ngắn có 1 cú ngã → đúng 1 `FallEvent`; Telegram ở chế độ mock/dry-run |
| Integration | API | `TestClient`: CRUD camera, safe zone, lọc event, feedback, xác thực token |
| Model | Training | Parity PyTorch–ONNX; overfit được 1 batch nhỏ (sanity check) |
| Hệ thống | Thủ công | Checklist DoD từng giai đoạn + soak test 2 giờ |

---

## 13. Timeline tổng

| Tuần | Giai đoạn | Kết quả bàn giao |
| :---: | :--- | :--- |
| 0 | Chuẩn bị môi trường | Repo, venv, YOLO-Pose chạy webcam, bot gửi được tin |
| 1 | GĐ1 — Ingestion, Ring Buffer, Pose/Track | Pipeline hiển thị khung xương + ID, clip MP4 trích xuất được |
| 2 | GĐ1 — Features, Scorer luật, State Machine, Privacy | Trạng thái realtime trên overlay, unit test lõi |
| 3 | GĐ1 — Telegram 2 chiều, SQLite, CLI runner | **MVP end-to-end: ngã → điện thoại nhận ảnh + clip** |
| 4 | GĐ2 — Dataset, trích keypoints, gán nhãn, chia tập | `datasets/keypoints/*.npz`, `splits.json`, video tự quay |
| 5 | GĐ2 — Train, ONNX, Ablation, Benchmark | Model ONNX tích hợp Hybrid, **bảng số liệu thật** |
| 6 | GĐ3 — Auto Safe Zone, DB, FastAPI, WebSocket | API hoàn chỉnh, stream MJPEG + telemetry |
| 7 | GĐ3 — Frontend Next.js | Dashboard, Safe Zone editor, biểu đồ, lịch sử sự kiện |
| 8 | GĐ4 — Docker, hardening, README, video demo | **Phát hành v1.0** + cập nhật CV |

```mermaid
flowchart LR
    P0["Tuần 0<br/>Setup"] --> P1["Tuần 1-3<br/>Core MVP"]
    P1 --> M1{{"Mốc 1: MVP cảnh báo Telegram"}}
    M1 --> P2["Tuần 4-5<br/>Data + Train + Ablation"]
    P2 --> M2{{"Mốc 2: Có số liệu cho CV"}}
    M2 --> P3["Tuần 6-7<br/>Safe Zone + API + Dashboard"]
    P3 --> P4["Tuần 8<br/>Docker + README + Demo"]
    P4 --> M3{{"Mốc 3: v1.0 lên GitHub"}}
```

> [!TIP]
> Nếu thời gian gấp (ví dụ cần nộp CV sớm), hoàn thành **Mốc 1 + Mốc 2** trước — đó là phần nhà tuyển dụng AI quan tâm nhất. Dashboard có thể tạm thay bằng cửa sổ OpenCV + Telegram và bổ sung sau.

---

## 14. Rủi ro & Phương án giảm thiểu

| Rủi ro | Mức độ | Giảm thiểu |
| :--- | :---: | :--- |
| Link tải Le2i/CAUCAFall hỏng | Trung bình | Dùng mirror Kaggle; tối thiểu URFD + video tự quay vẫn đủ cho pipeline và ablation |
| Domain gap: dataset quay góc thấp, khác camera nhà | Cao | Đặc trưng chuẩn hóa theo `H_ref`, augmentation xoay/che khuất, test riêng trên video tự quay, dữ liệu HITL để fine-tune |
| Ngã thật của người cao tuổi chậm hơn ngã giả lập | Cao | Nhánh `prolonged_lying` trong State Machine + kịch bản "ngã chậm" + time-warping 0.8× |
| ByteTrack đổi ID khi người chuyển từ đứng sang nằm | Cao | Cơ chế tái liên kết ID theo vị trí + giữ state theo `track_ttl_s` |
| Bị giường/bàn che khuất phần thân dưới | Trung bình | Mask độ tin cậy, keypoint dropout augmentation, Safe Zone |
| Nhiều người làm giảm FPS | Trung bình | YOLO xử lý nhiều người trong 1 lần chạy; temporal model batch theo track; giảm `imgsz` về 480 |
| DirectML backend tự viết tốn công | Trung bình | Coi là tùy chọn; mặc định ONNX CPU (đã đủ realtime với model nano) |
| Clip OpenCV `mp4v` không phát được trên Telegram | Thấp | Encode H.264 bằng `imageio-ffmpeg` (`libx264`, `yuv420p`) |
| Docker trên Windows không có webcam/DirectML | Đã biết | Docker dùng file/RTSP; webcam + DirectML chạy native (ghi rõ README) |
| Telegram rate limit / mạng chập chờn | Thấp | Cooldown, hàng đợi gửi có retry, lưu sự kiện vào DB trước rồi mới gửi |
| Frontend phình phạm vi, chiếm thời gian của phần AI | Trung bình | Timebox 2 tuần; làm Live Monitor + Events trước, Settings sau |
| Quyền riêng tư khi quay/phát video người khác | Trung bình | Privacy Mode mặc định `face_blur`, xin đồng ý, không đưa video gốc lên repo |

---

## 15. Checklist phát hành & Gợi ý CV

### 15.1. Checklist trước khi gắn vào CV
- [ ] Repo công khai, lịch sử commit rõ ràng (không commit một lần duy nhất).
- [ ] Không lộ token/secret trong lịch sử Git.
- [ ] README có GIF demo, kiến trúc, bảng Ablation **với số liệu thật**, benchmark, hạn chế.
- [ ] `docker compose up` chạy được trên một máy sạch.
- [ ] Test pass; có hướng dẫn tái lập kết quả huấn luyện.
- [ ] Video demo 2 phút + link trong README và CV.

### 15.2. Bullet CV mẫu (điền số liệu thật sau Giai đoạn 2)

**FallGuard AI — Real-time Vision-based Fall Detection System** · *Python, PyTorch, ONNX Runtime, YOLO-Pose, OpenCV, FastAPI, Next.js, Docker*
- Built a real-time multi-person fall detection pipeline combining **YOLO-Pose + ByteTrack**, scale-invariant kinematic features, a lightweight **BiGRU temporal classifier** and a **4-stage state machine**, reducing false alarms by **[X]%** vs. a static-posture baseline while reaching **[X]% event recall** under scene-level, cross-dataset evaluation (URFD, Le2i, CAUCAFall).
- Designed compute-efficient **auto safe zones** (periodic YOLO detection of beds/couches) and **privacy modes** (face blur from pose keypoints, skeleton-only rendering), sustaining **[X] FPS** on a consumer AMD laptop via **ONNX Runtime**.
- Shipped a **FastAPI + Next.js** remote monitoring dashboard with WebSocket telemetry and a **two-way Telegram bot** (ring-buffer pre/post-fall clips, human-in-the-loop false-alarm feedback for retraining), containerized with **Docker Compose**.

### 15.3. Câu hỏi phỏng vấn nên chuẩn bị
- Vì sao không chỉ phát hiện "người đang nằm"? Ablation chứng minh điều đó thế nào?
- Làm sao tránh data leakage khi tạo cửa sổ trượt từ video?
- Xử lý ID-switch, che khuất, nhiều người ra sao?
- Đánh đổi Recall – Precision – độ trễ được chọn thế nào cho bài toán chăm sóc người cao tuổi?
- Vì sao chọn BiGRU/1D-CNN thay vì ST-GCN? Khi nào nên chuyển sang ST-GCN?
- Nếu triển khai cho 100 camera thì kiến trúc phải thay đổi những gì?

---

## 16. Việc cần làm ngay

1. Cài Python 3.11, Node.js 20, Docker Desktop; tạo repo tại `C:\Users\Admin\.gemini\antigravity\scratch\fallguard-ai`.
2. Tạo Telegram Bot qua `@BotFather`, lưu token và `chat_id` vào `.env`.
3. Chạy thử `yolo pose track ... source=0` để ghi FPS baseline trên laptop.
4. Quay 2–3 video mẫu (1 ngã trên đệm, 1 ngồi bệt, 1 nằm lên giường) vào `samples/`.
5. Bắt đầu Giai đoạn 1 với `VideoSource` → `RingBuffer` → `PoseTracker`.
