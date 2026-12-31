# FallGuard AI

**Hệ thống Giám sát Thông minh & Phát hiện Té ngã Thời gian thực bằng AI và Computer Vision**

> [!NOTE]
> **Trạng thái dự án:** `🚧 Đang phát triển` — Tài liệu kế hoạch triển khai ([FallGuardAI_Plan.md](FallGuardAI_Plan.md)) và cấu trúc mã nguồn đã hoàn thiện. Các bảng số liệu thực nghiệm và benchmark bên dưới sẽ được cập nhật bằng kết quả đo thực tế ở Giai đoạn 2.

---

## Tổng quan

**FallGuard AI** là hệ thống phân tích video thời gian thực xử lý cục bộ (*local-first*), hướng tới hỗ trợ chăm sóc người cao tuổi, bệnh nhân và những người cần theo dõi an toàn. Điểm cốt lõi của hệ thống **không chỉ là phát hiện một người đang nằm trên sàn**, mà là theo dõi từng cá nhân theo thời gian, phân tích **sự thay đổi tư thế và diễn biến chuyển động**, kết hợp ngữ cảnh không gian (giường, ghế sofa) và tự động gửi cảnh báo tương tác đến điện thoại người thân.

<!-- Chèn GIF demo thực tế ở Giai đoạn 4 -->
<!-- ![FallGuard AI Demo](docs/demo.gif) -->

### Vì sao không chỉ phát hiện "người đang nằm"?

Các phương pháp kiểm tra tư thế tĩnh (chỉ dựa vào tỷ lệ chiều rộng/chiều cao khung bao hoặc phát hiện lớp "đang nằm") thường gây báo động giả liên tục trong môi trường nhà ở thực tế: ngồi bệt xuống sàn, cúi nhặt đồ, tập thể dục hay nằm nghỉ trên giường/sofa đều trông giống tư thế nằm. Ngược lại, nhiều tình huống té ngã ở người cao tuổi diễn ra **chậm** (trượt khỏi ghế, khuỵu gối rồi đổ xuống) nên dễ bị bỏ sót nếu chỉ đo tốc độ rơi mạnh.

FallGuard AI giải quyết đồng thời hai vấn đề này bằng **Kiến trúc AI lai theo chuỗi thời gian (Hybrid Temporal Architecture)**:
1. **Theo dõi đa đối tượng (`YOLO-Pose + ByteTrack`):** Tách riêng quỹ đạo khung xương (17 keypoints) của từng người trên một cửa sổ trượt được lấy mẫu lại theo thời gian thực.
2. **Đặc trưng động học bất biến tỷ lệ:** Chuẩn hóa tọa độ và vận tốc rơi theo chiều cao tham chiếu $H_{\text{ref}}$ của từng người và khoảng thời gian thực $\Delta t$ giữa các khung hình, giúp giảm nhạy cảm với khoảng cách camera và dao động FPS.
3. **Mô hình phân loại chuỗi thời gian (`BiGRU` / `1D-CNN`):** Học *quá trình chuyển trạng thái khi té ngã* thay vì học trạng thái nằm tĩnh.
4. **Máy trạng thái 4 tầng + Vùng an toàn tự động (Auto Safe Zone):** Xác nhận trạng thái bất động hay tự đứng dậy sau ngã, siết chặt ngưỡng kích hoạt trong vùng `bed`/`couch` (được nhận diện định kỳ bằng `YOLO Detection` mà không làm tụt FPS), xử lý lỗi đổi ID sau khi ngã và bổ sung nhánh `prolonged_lying` để phát hiện các cú ngã chậm ngoài vùng an toàn.

---

## Tính năng chính

* **Phát hiện & theo dõi đa người theo thời gian thực:** Hỗ trợ thống nhất 3 nguồn đầu vào (**File video, USB Webcam, Camera IP/RTSP**) với cơ chế tự kết nối lại (*exponential backoff*) và cảnh báo mất kết nối camera; kiến trúc đa luồng sẵn sàng chạy đồng thời 2–4 luồng.
* **Lõi AI lai theo chuỗi thời gian:** Chạy `YOLO11n-pose + ByteTrack` mỗi khung hình, chạy `YOLO11n` Object Detection định kỳ (mỗi 30–60 giây) để tự nhận diện vùng giường/sofa (**Auto Safe Zone**), kết hợp mô hình chuỗi thời gian nhẹ (`ONNX Runtime`) và **Máy trạng thái 4 tầng** (`NORMAL → SUSPECTED → CONFIRMED_FALL / SELF_RECOVERED`).
* **Bảo vệ quyền riêng tư cục bộ (Local-First Privacy):** Linh hoạt chuyển đổi giữa 3 chế độ `Full RGB`, `Face Blur` (làm mờ khuôn mặt trực tiếp từ 5 keypoints mặt của YOLO-Pose, không tốn thêm mô hình thứ hai) và `Skeleton-Only` (chỉ hiển thị khung xương trên nền tối).
* **Telegram Bot tương tác 2 chiều (Human-in-the-loop):**
  * Gửi ảnh chụp sự cố tức thì, ngay sau đó gửi kèm **đoạn clip ngắn H.264** (5 giây trước + 5 giây sau cú ngã) trích xuất từ bộ đệm vòng (Ring Buffer) trên RAM.
  * Tích hợp nút bấm **Xác nhận sự cố** (dừng nhắc lại) và **Báo nhầm** (tự động lưu chuỗi keypoints `.npz` vào tập *hard-negative* để tái huấn luyện mô hình).
  * Hỗ trợ nhắc lại định kỳ nếu chưa có người phản hồi và các lệnh chủ động: `/status`, `/snapshot`, `/privacy`, `/mute`.
* **Giao diện giám sát từ xa (Web Dashboard):** Tách riêng backend **FastAPI** và frontend **Next.js / React** với luồng video MJPEG trực tiếp, biểu đồ telemetry thời gian thực qua WebSocket ($p_{\text{fall}}$, góc nghiêng thân $\theta$, FPS), công cụ vẽ/chỉnh sửa đa giác Safe Zone trên Canvas và lịch sử xem lại sự kiện lưu trong SQLite.
* **Tối ưu đa phần cứng & Đóng gói Docker:** Chạy suy luận qua **ONNX Runtime** (CPU / DirectML trên GPU AMD / CUDA trên GPU NVIDIA) và triển khai nhanh bằng **Docker Compose**.

---

## Kiến trúc Hệ thống

```mermaid
flowchart LR
    subgraph Sources["Nguồn Video"]
        S1["File Video / Dataset"]
        S2["USB Webcam"]
        S3["Camera IP / RTSP"]
    end

    subgraph Backend["AI Backend (Python + FastAPI)"]
        RB["Ring Buffer (10-12s JPEG)"]
        YP["YOLO-Pose + ByteTrack (Mỗi frame)"]
        YD["YOLO Detection (Định kỳ 45s: Giường/Sofa)"]
        FE["Đặc trưng động học bất biến tỷ lệ"]
        TM["Temporal Scorer (BiGRU / 1D-CNN ONNX)"]
        SM["State Machine 4 tầng theo từng người"]
        PR["Privacy Renderer (Full / Blur / Skeleton)"]
        TG["Telegram Bot (2 chiều HITL + Nhắc lại)"]
        DB["SQLite + Lưu Clip / Keypoints"]
    end

    subgraph Frontend["Web Dashboard (Next.js + React)"]
        UI["Xem trực tiếp + Biểu đồ + Chỉnh Safe Zone + Lịch sử sự kiện"]
    end

    S1 --> RB
    S2 --> RB
    S3 --> RB
    RB --> YP
    RB -.-> YD
    YP --> FE
    YD --> SM
    FE --> TM
    TM --> SM
    YP --> PR
    SM --> PR
    SM --> DB
    SM --> TG
    RB --> TG
    TG -- "Xác nhận / Báo nhầm" --> DB
    PR --> UI
    DB --> UI
```

### Máy trạng thái 4 tầng (Per-Person State Machine)

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> SUSPECTED: "p_fall > th_enter (hoặc trong Safe Zone: p_fall > th_safe và rơi đột ngột)"
    NORMAL --> CONFIRMED_FALL: "Nằm thấp bất động kéo dài ngoài Safe Zone (nhánh ngã chậm)"
    SUSPECTED --> SELF_RECOVERED: "Tự đứng dậy ổn định liên tục >= 1.5s"
    SUSPECTED --> CONFIRMED_FALL: "Hết cửa sổ xác nhận (3-5s) vẫn nằm thấp / bất động"
    SUSPECTED --> NORMAL: "Nhiễu thoáng qua (không duy trì tư thế thấp)"
    SELF_RECOVERED --> NORMAL: "Ghi log sự kiện + thông báo mức nhẹ (tùy chọn)"
    CONFIRMED_FALL --> NORMAL: "Người thân xác nhận hoặc tự đứng dậy hẳn (sau cooldown)"
```

---

## Cấu trúc Thư mục

```text
fallguard-ai/
├── FallGuardAI_Plan.md          # Kế hoạch triển khai chi tiết 4 giai đoạn
├── docker-compose.yml           # Khởi chạy đồng thời backend + frontend bằng 1 lệnh
├── .env.example                 # Mẫu biến môi trường (Telegram Token, Chat IDs, API Token)
├── configs/
│   ├── default.yaml             # Cấu hình pipeline, State Machine, Privacy, camera
│   └── ablation/                # 4 cấu hình thực nghiệm: A_static, B_kinematic, C_temporal, D_hybrid
├── scripts/                     # Tải model, benchmark tốc độ suy luận, lấy Telegram chat_id
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── ingestion/           # VideoSource (auto-reconnect), RingBuffer, ClipWriter
│   │   ├── vision/              # PoseTracker, ONNX backend, ContextDetector, Privacy, Overlay
│   │   ├── core/                # Features, Scorers, TemporalModel, StateMachine, SafeZone
│   │   ├── alerting/            # TelegramBot, AlertService, DryRun
│   │   ├── storage/             # SQLite models & lưu mẫu hard-negative (HITL)
│   │   └── api/                 # FastAPI REST, luồng MJPEG, WebSocket telemetry
│   └── tests/                   # Unit & integration tests (pytest)
├── training/                    # Trích xuất keypoints, tool gán nhãn, train BiGRU/1D-CNN, đánh giá Ablation
├── frontend/                    # Web Dashboard Next.js App Router (LiveMonitor, Charts, SafeZoneEditor)
├── models/                      # Trọng số model (không commit lên Git)
├── samples/                     # Video mẫu ngắn phục vụ demo
├── datasets/                    # Dữ liệu gốc & keypoints đã cache (không commit lên Git)
└── data/                        # SQLite DB, clip sự cố, snapshot, mẫu HITL (không commit lên Git)
```

---

## Đánh giá Thực nghiệm & Benchmark

Toàn bộ thí nghiệm áp dụng quy tắc **chia tập theo cấp độ video / bối cảnh / đối tượng** (tuyệt đối không cắt chung một video vào cả tập train và test), kiểm thử trên dữ liệu cùng miền (URFD, Le2i), dữ liệu chéo bộ (CAUCAFall) và tập video sinh hoạt dễ gây nhầm (*hard-negative*) tự quay.

### Bảng Ablation Study *(Dự kiến cập nhật ở Giai đoạn 2)*

| Phiên bản | Phương pháp | Event Recall | Event Precision | F1-Score | FAR / giờ | Độ trễ phát hiện |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Static Baseline** | Luật tĩnh (tỷ lệ bbox + góc nằm ngang) | TBD | TBD | TBD | TBD | TBD |
| **B. Kinematic + SM** | Đặc trưng động học + State Machine 4 tầng | TBD | TBD | TBD | TBD | TBD |
| **C. Pure Temporal DL** | YOLO-Pose + BiGRU / 1D-CNN (không SM / Safe Zone) | TBD | TBD | TBD | TBD | TBD |
| **D. FallGuard Hybrid** | **YOLO-Pose + Auto Safe Zone + BiGRU/1D-CNN + State Machine 4 tầng** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### Benchmark Tốc độ Suy luận *(HP Victus 15 — Ryzen 5 7535HS + AMD RX 6550M)*

| Backend suy luận | Kích thước đầu vào | Độ trễ Pose (p50 / p95) | FPS toàn pipeline (1 người) |
| :--- | :---: | :---: | :---: |
| PyTorch (CPU) | 640×640 | TBD | TBD |
| ONNX Runtime (CPU) | 640×640 | TBD | TBD |
| ONNX Runtime (DirectML — RX 6550M) | 640×640 | TBD | TBD |

---

## Hướng dẫn Chạy nhanh *(Mục tiêu sau khi hoàn thiện code)*

### Yêu cầu môi trường
* **Docker Desktop** (chạy đóng gói với file video hoặc luồng RTSP), **hoặc**
* **Python 3.11** + **Node.js 20 LTS** (chạy trực tiếp trên Windows để dùng USB Webcam và tăng tốc GPU AMD qua DirectML).
* **Telegram Bot Token** miễn phí tạo từ `@BotFather` *(tùy chọn — hệ thống hỗ trợ chế độ dry-run khi chưa cấu hình token)*.

### 1. Cấu hình biến môi trường
```bash
cp .env.example .env
# Mở file .env và điền TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS, API_TOKEN
```

### 2. Chạy bằng Docker Compose (File video / Camera RTSP)
> **Lưu ý trên Windows Docker Desktop:** Container không truy cập trực tiếp được USB webcam và không hỗ trợ DirectML. Hãy dùng Docker với file video hoặc luồng RTSP (ví dụ ứng dụng *IP Webcam* trên điện thoại), hoặc chạy trực tiếp bên dưới nếu cần webcam/DirectML.

```bash
python scripts/download_models.py
docker compose up --build
```
Truy cập giao diện giám sát tại `http://localhost:3000` (tài liệu API tại `http://localhost:8000/docs`).

### 3. Chạy trực tiếp trên Windows (Hỗ trợ USB Webcam & AMD DirectML / CUDA)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python scripts/download_models.py

# Chạy chế độ CLI MVP (cửa sổ OpenCV + cảnh báo Telegram)
cd backend
python -m app.run --config ../configs/default.yaml --source 0 --show --privacy face_blur
```

### 4. Tái lập Huấn luyện & Đánh giá Ablation *(Giai đoạn 2)*
```bash
python training/extract_keypoints.py --dataset all
python training/train.py --model bigru --config configs/default.yaml
python training/evaluate_ablation.py --splits datasets/splits.json
```

---

## Lộ trình Triển khai

* [x] **Thiết kế & Khung dự án:** Hoàn thiện tài liệu kiến trúc, kế hoạch 4 giai đoạn và cấu trúc thư mục
* [ ] **Giai đoạn 1 — Core MVP:** Luồng video hợp nhất, Ring Buffer xuất clip, YOLO-Pose + ByteTrack, đặc trưng động học, State Machine 4 tầng, 3 chế độ Privacy, Telegram Bot 2 chiều
* [ ] **Giai đoạn 2 — Temporal DL & Ablation:** Trích xuất keypoints dataset, huấn luyện & so sánh BiGRU vs 1D-CNN, export ONNX, đánh giá theo bối cảnh và benchmark phần cứng
* [ ] **Giai đoạn 3 — Web Dashboard & Auto Safe Zone:** Bộ nhận diện ngữ cảnh định kỳ, FastAPI + SQLite + WebSocket telemetry, giao diện Next.js & trình chỉnh sửa Safe Zone
* [ ] **Giai đoạn 4 — Docker & Hoàn thiện Portfolio:** Đóng gói Docker Compose, kiểm thử ổn định 2 giờ, quay video demo và hoàn thiện báo cáo kết quả

---

## Quyền riêng tư, Đạo đức & Giới hạn hệ thống

* **Xử lý cục bộ (Local-First):** Toàn bộ khung hình được phân tích ngay trên máy tại chỗ, không truyền phát video liên tục lên máy chủ đám mây. Chỉ ảnh chụp và đoạn clip sự cố (tuân theo chế độ `face_blur` hoặc `skeleton`) được gửi tới danh sách `chat_id` đã xác thực trên Telegram.
* **Tuyên bố miễn trừ y tế:** FallGuard AI là công cụ hỗ trợ an toàn bằng Thị giác máy tính, **không phải** thiết bị y tế được chứng nhận và không thay thế người chăm sóc hay dịch vụ cấp cứu.
* **Giới hạn hiện tại:** Trường hợp bị nhiều đồ nội thất che khuất nghiêm trọng, môi trường tối hoàn toàn không có hồng ngoại và sai khác góc camera so với dữ liệu huấn luyện là những thách thức còn tồn tại, được cải thiện dần qua tập kiểm thử thực tế và vòng lặp phản hồi Human-in-the-loop.

## Trích dẫn Bộ dữ liệu

* **UR Fall Detection Dataset (URFD)** — Bogdan Kwolek, Michal Kepski, *Computer Methods and Programs in Biomedicine*, 2014.
* **Le2i Fall Detection Dataset** — Imen Charfi et al., *Journal of Electronic Imaging*, 2013.
* **CAUCAFall Dataset** — José Camilo Eraso et al., *Data in Brief*, 2022.
