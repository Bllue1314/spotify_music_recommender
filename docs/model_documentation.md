# Model Documentation

## Bài toán

Content-based music recommendation: với một bài hát đầu vào thuộc catalog, tìm các bài có biểu diễn đặc trưng gần nhất.

## Biểu diễn đặc trưng

- 10 audio features được biến đổi log1p ở bốn cột lệch phải được chỉ định, sau đó chuẩn hóa bằng `StandardScaler`.
- Notebook 02 còn tạo multi-hot genre và ghép với trọng số 0.3 để phân tích/đầu ra bổ sung.
- Theo notebook 03 và 04, KMeans và Cosine recommender sử dụng ma trận audio-only `processed_features.csv`.

## Mô hình phân cụm

KMeans; notebook khảo sát K từ 2 đến 15, tính inertia, Silhouette, Davies–Bouldin và kiểm tra ổn định bằng Adjusted Rand Index. Giá trị K được chốt bởi cell `K_CHOSEN` sau phân tích. Artifact đi kèm hiện mô tả 8 cụm trong `cluster_names.json`; cần chạy notebook 03 nếu muốn tái huấn luyện và tái tạo toàn bộ biểu đồ/chỉ số chọn K.

## Sinh gợi ý

1. Tra cứu track trong dataframe catalog.
2. Lấy cluster label đã tính.
3. Tính Cosine Similarity giữa vector truy vấn và các vector ứng viên trong cùng cluster.
4. Sắp xếp giảm dần và trả Top-N; fallback về toàn catalog nếu cluster không đủ ứng viên.
5. Có thể giới hạn số bài mỗi nghệ sĩ để tăng đa dạng.

## Artifact

- `scaler.joblib`: StandardScaler của audio features.
- `kmeans_model.joblib`: KMeans đã huấn luyện.
- `pca_2d.joblib`: PCA dùng trực quan hóa 2 chiều.
- `feature_columns.json`: tên cột, log1p features, genre columns, genre weight và random state.
- `cluster_names.json`: tên diễn giải các cụm.
- `metadata.json`: metadata bổ sung được tạo bởi script pipeline mới; không ghi đè artifact notebook cũ trừ khi chạy script.

## Giới hạn và diễn giải

Các metric trong notebook 04 được tính từ genre và feature của catalog, không phải phản hồi người dùng. Overlap so với Cosine toàn catalog phản ánh mức trùng của kết quả với baseline tìm kiếm toàn bộ; không phải nhãn đúng/sai. Thời gian chạy phụ thuộc máy, trạng thái cache, tải hệ thống và cách đo.
