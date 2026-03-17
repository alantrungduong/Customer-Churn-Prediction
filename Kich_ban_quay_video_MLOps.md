# Kịch Bản Quay Video Báo Cáo Project MLOps: Customer Churn Prediction

Đây là kịch bản chi tiết để bạn có thể vừa nói / trình bày, vừa thao tác gõ lệnh (hoặc copy-paste lệnh) một cách mượt mà để quay video báo cáo.

---

## Mở đầu: Giới thiệu dự án và Workflow (Khoảng 1-2 phút)

**Lời dẫn:**
> "Xin chào thầy/cô và các bạn. Hôm nay nhóm mình xin trình bày về Đồ án MLOps với chủ đề: **Hệ thống Dự đoán Khách hàng Rời bỏ (Customer Churn Prediction)**.
> Mục tiêu của dự án là xây dựng một pipeline end-to-end từ việc quản lý dữ liệu, huấn luyện mô hình, đến lúc triển khai thực tế (Serving) theo đúng chuẩn MLOps."

**Trình bày Workflow (Mở hình ảnh Architecture/Workflow nếu có, hoặc chỉ vào Source Code):**
> "Kiến trúc hệ thống của chúng em sử dụng các công nghệ sau:
> - **Hạ tầng (Infrastructure):** Dự án sử dụng linh hoạt hai không gian lưu trữ chuẩn S3: **AWS S3** thực tế trên Cloud (dùng cho Data Version Control) và **MinIO** (đóng vai trò như S3 cục bộ để lưu trữ Artifact của Model từ MLflow). Các dịch vụ cốt lõi như MLflow Server, MinIO, và MySQL Database đều được đóng gói và chạy thông qua Docker Compose.
> - **Data Pipeline:** Sử dụng **DVC (Data Version Control)** để version hóa và đồng bộ dữ liệu training trực tiếp với remote bucket trên **AWS S3**.
> - **Model Pipeline:** Xây dựng quy trình Huấn luyện (Train), Đánh giá (Eval) và Đăng ký mô hình (Model Registry). Sử dụng **MLflow** để tracking các tham số và metrics.
> - **Serving Pipeline:** Đóng gói mô hình thành REST API với **FastAPI** và cung cấp giao diện người dùng trực quan bằng **Gradio UI** qua Docker."

---

## Bước 1: Khởi động Hạ tầng cốt lõi (Infrastructure)

**Thao tác gõ lệnh / Mở Terminal:**
1. Mở terminal, hướng vào thư mục dự án `aio2025-mlops-project01`.
2. Truy cập thư mục `infra/docker/mlflow` và chạy Docker Compose.

```powershell
# Bạn có thể copy sẵn lệnh này thay vì gõ
cd infra/docker/mlflow
docker-compose up -d
```

**Lời dẫn:**
> "Bước đầu tiên, chúng em sẽ khởi động hạ tầng lưu trữ và tracking. File `docker-compose.yml` này sẽ bật lên MLflow Server, cơ sở dữ liệu MySQL và MinIO S3 Server.
> Em sẽ mở **MinIO Console** ở địa chỉ `localhost:9001` để thầy cô xem trước bucket lưu trữ (chỉ vào bucket `mlflow`). 
> Tiếp theo là **MLflow UI** ở địa chỉ `localhost:5000` (hiện tại chưa có Run nào hoặc chỉ có các Run cũ)."

---

## Bước 2: Quản lý Dữ liệu với DVC (Data Pipeline)

**Thao tác:** (Chạy một lệnh dvc lệnh cơ bản để chứng minh)
```powershell
cd ../../../  # Quay lại thư mục gốc dự án
dvc pull
```

**Lời dẫn:**
> "Đối với dữ liệu training, vì tính bảo mật và quy mô, dự án lưu trữ hoàn toàn trên remote bucket của **AWS S3** thông qua **DVC**. Khi gõ lệnh `dvc pull`, dữ liệu chuẩn hóa mới nhất lập tức được kéo từ cloud AWS về môi trường local (`data-pipeline/data/processed/df_processed.csv`). Điều này giúp tránh việc gửi file rác qua GitHub cũng như đảm bảo tính nhất quán của dữ liệu chia sẻ giữa các thành viên."

---

## Bước 3: Huấn luyện và Tracking Mô hình (Model Pipeline)

**Thao tác:**
Chạy tập lệnh train mô hình Logistic Regression. Hãy chuẩn bị sẵn lệnh này ở Notepad để paste cho lẹ.

```powershell
# Chú ý: Cần kích hoạt môi trường ảo chứa thư viện đầy đủ (ví dụ: conda activate churn_mlops)
python model_pipeline/src/scripts/train.py `
  --config "model_pipeline/src/config/logistic_regression.yaml" `
  --training-data-path "data-pipeline/data/processed/df_processed.csv" `
  --run-name "logistic_regression_baseline"
```

**Lời dẫn (Trong lúc đợi chạy):**
> "Bây giờ, chúng em tiến hành huấn luyện mô hình. Ở đây chúng em dùng mô hình **Logistic Regression**. Script sẽ dùng dữ liệu `df_processed.csv`, sau đó đẩy toàn bộ tiến trình training này lên MLflow."

**Thao tác ngay sau khi chạy xong:**
1. Mở trình duyệt, vào MLflow `http://localhost:5000` (Tải lại trang).
2. Click vào Run vừa chạy xong mang tên `logistic_regression_baseline`.
3. Chỉ vào các phần: Parameters, Metrics, và đặc biệt kéo xuống phần **Artifacts** để thấy file `MLmodel` và `model.pkl` đã được đẩy lên MinIO S3 thành công.

---

## Bước 4: Đánh giá (Evaluation) và Đăng ký mô hình (Model Registry)

**Thao tác:**
Lấy ID của Run vừa train (Run ID) từ giao diện MLflow. Sau đó chạy lệnh Đánh giá (Eval).

```powershell
python model_pipeline/src/scripts/eval.py `
  --config "model_pipeline/src/config/logistic_regression.yaml" `
  --run-id "<SỬ DỤNG_RUN_ID_VỪA_TAO_Ở_BUỚC_3>" `
  --eval-data-path "data-pipeline/data/processed/df_processed.csv" `
  --output-path-prediction "model_pipeline/prediction_folder/prediction.csv" `
  --validate-thresholds
```

**Lời dẫn:**
> "Sau khi kiểm tra metrics thỏa mãn, em sẽ tiến hành đăng ký mô hình này vào MLflow Model Registry để sử dụng cho production."

**Thao tác (Đăng ký & Set Alias `champion`):**
```powershell
# Lệnh 1: Đăng ký model
python model_pipeline/src/scripts/register_model.py `
  --config "model_pipeline/src/config/logistic_regression.yaml" `
  register `
  --run-id "<SỬ DỤNG_RUN_ID_VỪA_TAO_Ở_BUỚC_3>" `
  --model-name "customer_churn_model" `
  --description "Logistic Regression baseline"

# Lệnh 2: Set Alias cho mô hình thành "champion"
python model_pipeline/src/scripts/register_model.py `
  --config "model_pipeline/src/config/logistic_regression.yaml" `
  set-alias `
  --model-name "customer_churn_model" `
  --version "1" `
  --alias "champion"
```

**Lời dẫn & Mở UI:**
> "Em sử dụng lệnh `set-alias` để gắn nhãn mô hình này là **champion**. Từ nay về sau, các hệ thống bên kia (API) chỉ việc kéo mô hình có tên `customer_churn_model@champion` về chạy mà không cần quan tâm version nào đang là version tốt nhất. Trong giao diện MLflow (Mở mục Models tab), chúng ta có thể thấy rõ alias này."

---

## Bước 5: Triển khai Model API và Giao diện UI (Serving Pipeline)

**Thao tác:**
Di chuyển sang thư mục `serving_pipeline` và bật docker-compose.

```powershell
cd serving_pipeline
docker-compose up -d
```

**Lời dẫn:**
> "Phần cuối của chu trình MLOps là Triển khai (Serving). Khối Serving này được chúng em đóng gói toàn bộ bởi **Docker Compose**, gồm 2 container:
> 1. Dịch vụ **Backend API (FastAPI)**: Chạy trên port 8000. Backend này lúc khởi động sẽ tự động kết nối vào MLflow (Tracking URI), chui vào MinIO S3 bằng boto3 AWS Config để download thư mục model `champion` về và load vào memory.
> 2. Dịch vụ **Frontend (Gradio UI)**: Chạy trên Port 7860, là giao diện người dùng trỏ trực tiếp đến FastAPI."

*(Chờ 1 lát cho container khởi động chạy xong)* Đầu tiên, mở `http://localhost:8000/docs` trên trình duyệt.

> "Ở port 8000, API bằng FastAPI đã cung cấp sẵn giao diện OpenAPI Swagger, gồm cổng Health Check và cổng POST `predict/`."

---

## Bước 6: Demo Giao Diện Người Dùng Gradio

**Thao tác:** Mở tab mới, truy cập **`http://localhost:7860`**

**Lời dẫn & Thao tác trên giao diện:**
> "Và đây là Giao diện hiển thị trực quan cho người dùng cuối bằng Gradio. Tại đây chuyên viên tư vấn khách hàng có thể nhập thông tin của một khách hàng vào form form định dạng."

*(Vừa nói vừa tùy chọn một vài thông số (kéo thanh ngẫu nhiên): Age 45, Tenure 5 tháng (để tăng rủi ro rời bỏ), Support Calls 8, Total Spend nhỏ...)*

> "Dữ liệu sau khi bấm nút **Predict Churn** sẽ lập tức bắn một Request API dạng JSON sang cho FastAPI. Sau đó Model Machine Learning sẽ trả về kết quả và cập nhật hiển thị."
> 
> *(Chờ báo kết quả: ACTIVE hoặc CHURN)*
> 
> "Nếu kết quả là **CHURN**, giao diện sẽ cảnh báo nhân viên rằng khách hàng này dự kiến sẽ rời bỏ dịch vụ, từ đó có thể tung các mã khuyến mãi giữ chân kịp thời."

---

## Kết Thúc

**Lời dẫn:**
> "Đó là toàn bộ hành trình của một vòng đời sản phẩm Mô hình Học Máy tiêu chuẩn mà nhóm em đã xây dựng. Từ thu thập data (DVC), tracking và quản lý version (MLflow), và CI/CD deployment cơ bản bằng Docker và REST FastAPI. 
> Cảm ơn thầy/cô và các bạn đã theo dõi phần demo."
