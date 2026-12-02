# Spotify Music Recommender API

API được xây dựng bằng FastAPI, sử dụng lại `SpotifyRecommender` và các file đã xử lý trong đồ án. API **không train lại KMeans khi khởi động**.

## 1. Cài đặt

Mở terminal tại thư mục gốc `spotify_music_recommender`:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Chạy API

```bash
python -m uvicorn api.main:app --reload
```

Mặc định API chạy tại `http://127.0.0.1:8000`.

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health check: http://127.0.0.1:8000/health

Nếu máy không nhận lệnh `uvicorn`, dùng đúng lệnh `python -m uvicorn` ở trên để chạy trong Python environment hiện tại.

## 3. Endpoints

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/` | Thông tin API |
| GET | `/health` | Trạng thái API, số bài hát và số cụm |
| GET | `/api/v1/tracks/search?q=love&limit=10` | Tìm bài hát theo tên |
| GET | `/api/v1/tracks/{track_name}?artist=...` | Lấy thông tin bài hát |
| POST | `/api/v1/recommendations` | Gợi ý bài hát tương tự |
| GET | `/api/v1/clusters` | Danh sách cụm và số bài hát mỗi cụm |

## 4. Gọi thử API

### Search track

```http
GET http://127.0.0.1:8000/api/v1/tracks/search?q=Unholy&limit=5
```

### Recommend

```http
POST http://127.0.0.1:8000/api/v1/recommendations
Content-Type: application/json
```

Body:

```json
{
  "track_name": "Unholy (feat. Kim Petras)",
  "artist": "Sam Smith",
  "top_n": 10,
  "same_cluster": true,
  "max_per_artist": 2
}
```

`artist` có thể bỏ qua nếu tên bài hát đủ để xác định. `same_cluster=true` ưu tiên tìm trong cùng cụm KMeans; nếu cụm không đủ số lượng ứng viên, recommender tự mở rộng sang toàn catalog theo logic sẵn có.

### Postman

Tạo request mới, nhập URL như trên. Với endpoint recommendation chọn **POST → Body → raw → JSON**, dán JSON mẫu và nhấn Send. Không cần token/API key ở phiên bản hiện tại.

## 5. Cấu trúc dữ liệu cần có

API cần các file sau, được tạo từ notebook của đồ án:

- `data/clustered_spotify.csv`
- `data/processed_features.csv`
- `models/cluster_names.json`

`clustered_spotify.csv` và `processed_features.csv` phải có cùng số lượng và thứ tự `track_id`. API kiểm tra tính nhất quán này khi khởi động.

## 6. Mã lỗi thường gặp

- `404`: không tìm thấy bài hát trong catalog.
- `422`: body/query không hợp lệ, ví dụ `top_n` ngoài khoảng 1–50.
- `503`: recommender chưa sẵn sàng hoặc chưa nạp dữ liệu.
- Lỗi khởi động do thiếu file: kiểm tra dữ liệu/artifact nêu ở mục 5; chạy notebook 01–03 hoặc khôi phục các file có sẵn trong ZIP.

## 7. Cấu hình đường dẫn và CORS

Có thể thiết lập biến môi trường:

- `SPOTIFY_DATA_DIR`: thư mục chứa các CSV dữ liệu.
- `SPOTIFY_MODEL_DIR`: thư mục chứa `cluster_names.json`.
- `CORS_ORIGINS`: danh sách origin phân tách bằng dấu phẩy; mặc định `*` cho thử nghiệm local.

Ví dụ PowerShell:

```powershell
$env:CORS_ORIGINS="http://localhost:5173"
python -m uvicorn api.main:app --reload
```

API này chạy local; để người khác truy cập qua Internet cần triển khai lên một hosting/server riêng.
