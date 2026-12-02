# Spotify Music Recommender

Đồ án xây dựng hệ thống gợi ý bài hát dựa trên đặc trưng âm thanh và thể loại. Pipeline nghiên cứu được trình bày trong bốn notebook; thư mục `src/` bổ sung các hàm Python có thể tái sử dụng ngoài notebook.

## 1. Mục tiêu và phạm vi

Hệ thống nhận một bài hát đã có trong catalog, tìm các bài tương tự và xếp hạng theo Cosine Similarity. Quy trình gợi ý chính gồm hai giai đoạn:

1. KMeans phân cụm các bài hát dựa trên 10 audio features đã chuẩn hóa.
2. Tìm Top-N bài tương tự trong cùng cụm bằng Cosine Similarity. Nếu cụm không đủ số ứng viên, hệ thống mở rộng tìm kiếm ra toàn bộ catalog.

Đây là content-based recommendation dựa trên metadata/audio features; dự án chưa học sở thích cá nhân từ lịch sử nghe của người dùng.

## 2. Công nghệ

- Python 3.12 (môi trường phát triển được khai báo cho đồ án).
- pandas, NumPy: xử lý dữ liệu.
- scikit-learn: StandardScaler, MultiLabelBinarizer, KMeans, PCA và các metric.
- Matplotlib, Seaborn: trực quan hóa.
- joblib: lưu mô hình và scaler.
- Jupyter Notebook: thực hiện EDA, feature engineering, clustering và đánh giá.

Cài các thư viện:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Các phiên bản trong `requirements.txt` là ngưỡng tương thích tối thiểu, không phải bản khóa tái lập tuyệt đối. Để đóng băng môi trường đã chạy thành công, dùng `pip freeze > requirements-lock.txt` trong chính môi trường đó.

## 3. Cấu trúc dự án

```text
spotify_music_recommender/
├── config.yaml
├── api/                  # FastAPI service, Swagger UI and API guide
├── data/                 # dữ liệu nguồn, đã làm sạch, đặc trưng và kết quả hiện có
├── docs/                 # tài liệu dữ liệu và mô hình
├── figures/              # biểu đồ được notebook tạo ra
├── models/               # scaler, KMeans, PCA và metadata
├── notebooks/            # 4 notebook nghiên cứu theo thứ tự
├── reports/figures/      # vị trí chuẩn hóa cho hình báo cáo
├── results/evaluation/   # vị trí lưu kết quả đánh giá bổ sung
├── scripts/              # script chạy pipeline
├── src/                  # mã nguồn có thể tái sử dụng
└── tests/                # kiểm thử đơn vị
```

## 4. Quy trình thực hiện

| Notebook | Nội dung | Đầu ra chính |
|---|---|---|
| `01_EDA_and_Data_Cleaning.ipynb` | Khám phá dữ liệu, kiểm tra thiếu/trùng/bất thường, hợp nhất genre | `data/cleaned_spotify.csv`, hình EDA |
| `02_Feature_Engineering_and_Preprocessing.ipynb` | Log1p, StandardScaler, mã hóa genre và tạo ma trận đặc trưng | `processed_features`, `processed_features_with_genre`, `models/scaler.joblib`, `feature_columns.json` |
| `03_KMeans_Clustering_and_Profiling.ipynb` | Chọn K, đánh giá silhouette/DB, kiểm tra ARI, profiling và PCA | `clustered_spotify.csv`, KMeans, PCA, tên cụm |
| `04_Recommendation_Engine_and_Evaluation.ipynb` | Tra cứu bài, gợi ý hai giai đoạn và đánh giá offline | bảng đánh giá và hình so sánh |

**Lưu ý khi chạy notebook:** các notebook dùng đường dẫn tương đối như `../data`, vì vậy hãy mở Jupyter với thư mục làm việc là `notebooks/` hoặc điều chỉnh working directory cho phù hợp. Chạy lần lượt từ notebook 01 đến 04 để bảo đảm các file đầu ra đã tồn tại.

## 5. Chạy pipeline bằng script

Từ thư mục gốc dự án:

```bash
python scripts/run_pipeline.py
```

Script đọc `data/dataset.csv`, làm sạch dữ liệu, tạo audio features, huấn luyện KMeans theo `config.yaml` và lưu các artifact. Script này là đường chạy pipeline cốt lõi; nó **không** thay thế toàn bộ phân tích chọn K, ARI stability, PCA, biểu đồ và vòng đánh giá 300 truy vấn trong notebook 03–04.

## 6. Sử dụng recommender từ Python

Ví dụ sau dùng các file đã được notebook tạo ra:

```python
import json
import joblib
import pandas as pd
from src.recommender.engine import SpotifyRecommender

tracks = pd.read_csv("data/clustered_spotify.csv")
features = pd.read_csv("data/processed_features.csv", index_col=0)
metadata = json.load(open("models/cluster_names.json", encoding="utf-8"))
recommender = SpotifyRecommender(
    tracks, features, tracks["cluster_label"].to_numpy(), metadata.get("names", {})
)
print(recommender.search_tracks("love", top=5))
print(recommender.recommend("Tên bài hát", artist="Tên nghệ sĩ", top_n=10))
```

Tên bài phải tồn tại trong catalog. Bản hiện tại chưa có quy trình lấy audio features cho bài hát mới từ bên ngoài catalog, nên chưa thể gợi ý trực tiếp cho một bài chưa có trong dữ liệu.

## 7. Đánh giá và cách diễn giải

Notebook 04 lấy mẫu truy vấn ngẫu nhiên từ chính catalog và so sánh tìm kiếm hai giai đoạn với Cosine toàn catalog và các baseline ngẫu nhiên. Các chỉ số gồm Genre Precision@N (có giao genre), Mean Cosine, Diversity, Same-cluster ratio, Overlap@N so với tìm toàn catalog và thời gian truy vấn.

Đây là đánh giá offline theo catalog, hữu ích để xem mức tương đồng, độ đa dạng và sự đánh đổi tốc độ/độ phủ so với tìm kiếm toàn bộ. Nó **không** phải độ chính xác theo sở thích người dùng, vì chưa có nhãn relevance, lịch sử nghe hoặc đánh giá của người dùng. `Genre Precision` cũng không nên diễn giải thành “tỷ lệ người dùng thích”.

## 8. REST API (Swagger / Postman)

Đồ án có REST API bằng FastAPI, sử dụng lại dữ liệu và recommender đã có, không train lại khi nhận request. Cài dependencies từ `requirements.txt`, sau đó chạy tại thư mục gốc:

```bash
python -m uvicorn api.main:app --reload
```

Mở Swagger UI tại `http://127.0.0.1:8000/docs`. Các endpoint gồm `GET /health`, `GET /api/v1/tracks/search`, `GET /api/v1/tracks/{track_name}`, `POST /api/v1/recommendations` và `GET /api/v1/clusters`. Postman có thể gọi cùng URL; với endpoint recommendation chọn POST, Body → raw → JSON. Xem `api/README.md` để biết request mẫu, cấu hình và xử lý lỗi. API hiện chạy local, chưa được deploy public.

## 9. Kiểm thử

```bash
python -m pytest -q
```

Các test kiểm tra hợp đồng cơ bản của hàm làm sạch, tạo đặc trưng, KMeans và recommender trên dữ liệu nhỏ giả lập; chúng không chạy lại toàn bộ dataset lớn.

## 10. Giới hạn hiện tại và hướng phát triển

- Gợi ý hiện chỉ áp dụng cho track có trong catalog.
- Đánh giá chưa có user feedback hoặc tập relevance độc lập; có thể bổ sung Recall@K, NDCG@K khi có ground truth phù hợp.
- Cần lưu phiên bản thư viện thực tế và checksum dữ liệu để tái lập chặt chẽ hơn.
- Có thể bổ sung pipeline nhận track mới (audio feature extraction → cùng phép biến đổi → scaler → KMeans predict → cosine ranking) khi có nguồn features đáng tin cậy.
- API, giao diện web, Docker và triển khai cloud là các hướng mở rộng, không phải thành phần bắt buộc của phiên bản đồ án hiện tại.

## 11. Cấu hình

Các tham số pipeline cốt lõi được đặt trong `config.yaml`: `genre_weight`, các cột log1p, số cụm K, `n_init`, `random_state`, Top-N và số truy vấn đánh giá. Lưu ý notebook nghiên cứu vẫn có một số tham số được khai báo trực tiếp trong từng notebook; thay đổi `config.yaml` không tự động thay đổi các cell đó.
