# Data Dictionary

Tài liệu này mô tả các trường được sử dụng trong pipeline; không thay thế schema đầy đủ của file nguồn.

## Định danh và mô tả bài hát

| Trường | Ý nghĩa sử dụng |
|---|---|
| `track_id` | Mã định danh track trong dataset; dùng để kiểm tra thứ tự đồng bộ với feature matrix. |
| `track_name` | Tên bài hát; dùng để tra cứu. |
| `artists` | Nghệ sĩ; có thể chứa nhiều tên phân tách bằng dấu `;`. |
| `album_name` | Tên album nếu có trong nguồn. |
| `track_genre` | Genre chính/nhãn genre của bản ghi nguồn. |
| `genres` | Danh sách genre đã hợp nhất, lưu dưới dạng chuỗi phân tách bởi `|`. |
| `n_genres` | Số genre trong `genres`. |
| `popularity` | Điểm popularity có trong dataset; dùng để chọn bản ghi đại diện và sắp xếp kết quả tra cứu. |
| `cluster_label` | Nhãn cụm KMeans được gán sau khi huấn luyện. |

## Audio features

Mười cột đầu vào cho KMeans: `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`.

Trong bước tiền xử lý, `duration_ms`, `speechiness`, `instrumentalness` và `liveness` được biến đổi `log1p`, sau đó 10 cột audio được chuẩn hóa bằng `StandardScaler`. Genre được mã hóa multi-hot; ma trận kết hợp áp dụng trọng số genre mặc định 0.3. Notebook 03 huấn luyện KMeans trên ma trận audio-only, không phải ma trận audio + genre.

## Các file dữ liệu

| File | Nội dung |
|---|---|
| `dataset.csv` | Dữ liệu nguồn đầu vào. |
| `cleaned_spotify.csv` | Dữ liệu sau lọc bản ghi thiếu/bất thường và hợp nhất genre. |
| `processed_features.csv` | Audio feature matrix đã chuẩn hóa, index là `track_id`. |
| `processed_features_with_genre.csv` | Audio features ghép genre multi-hot có trọng số. |
| `clustered_spotify.csv` | Metadata bài hát kèm `cluster_label`. |
| `evaluation_results.csv` | Kết quả tổng hợp đánh giá các phương pháp. |
| `evaluation_by_cluster.csv` | Kết quả phương pháp hai giai đoạn theo cụm. |
