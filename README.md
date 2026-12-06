# Urban Air Quality Mining & AQI Prediction

> **Bài tập lớn môn Khai phá dữ liệu (CO3029)** · Dự báo PM2.5 giờ kế tiếp và phân loại mức ô nhiễm

Dự án sử dụng dữ liệu quan trắc lịch sử từ **OpenAQ** để khám phá chất lượng không khí, huấn luyện các mô hình dự báo PM2.5 tại **t+1** và xây dựng dashboard **Streamlit** với XGBoost, LSTM, AQI PM2.5 ước tính và khuyến nghị sức khỏe. 

Xem chi tiết web demo tại: [https://urban-air-quality-mining-261.streamlit.app/](https://urban-air-quality-mining-261.streamlit.app/)

## 1. Chạy Web demo

Thực hiện tại **thư mục gốc repository**:

```bash
# Tạo và kích hoạt môi trường ảo (thực hiện một lần)
python -m venv .venv
```

- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
- **macOS/Linux:** `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

> [!IMPORTANT]
> Web demo cần dữ liệu tại `data/processed/openaq_cmt8_preprocessed.csv` và checkpoint trong `artifacts/models/`. Nếu chưa có, hãy thực hiện **mục 2–3** trước. Để chạy LSTM, cần thêm checkpoint, config, hai scaler và các thư viện trong `requirements.txt` (nếu môi trường hiện tại chưa có).

Dashboard gồm **Tổng quan**, **Khám phá dữ liệu**, **Dự báo** và **Insights**. Chế độ dự báo hỗ trợ XGBoost/LSTM trên dữ liệu lịch sử, so sánh mô hình và CSV batch cho XGBoost; trang Insights có kết quả đánh giá và giải thích XGBoost bằng SHAP.

## 2. Nguồn dataset và cách tải

- **Nguồn:** [OpenAQ – location 3276359](https://explore.openaq.org/locations/3276359), TP. Hồ Chí Minh, Việt Nam.
- **Dữ liệu:** quan trắc theo giờ, gồm PM1, PM2.5, PM10, nhiệt độ, độ ẩm tương đối và số hạt PM0.3 (độ phủ tùy thông số).
- **Phạm vi thời gian:** 19/11/2024 – 11/11/2026 theo bản dữ liệu nhóm sử dụng.

Tải dữ liệu lưu trữ và gộp thành CSV theo giờ:

```bash
python scripts/prepare-dataset/download_openaq_archive.py
python scripts/prepare-dataset/merge_openaq_archive.py
```

**Đường dẫn đầu ra:** `data/raw/openaq_cmt8_2y_hourly.csv` (dữ liệu lưu trữ tải về ở `data/raw/openaq_cmt8_2y/`).

> [!NOTE]
> Dữ liệu có **hai giai đoạn metadata/vị trí** không trùng thời gian. Cả hai được giữ để EDA; chỉ đoạn **CMT8** được chọn cho huấn luyện và dự báo. Đây là dữ liệu **lịch sử**, không phải nguồn quan trắc realtime.

## 3. Chạy EDA, tiền xử lý, Modeling và Evaluation

Các lệnh dưới đây chạy **theo thứ tự**, từ thư mục gốc repository sau khi cài dependencies ở mục 1:

| Bước | Lệnh chạy | Đầu ra chính |
|---|---|---|
| **EDA + Preprocessing** | `python scripts/eda.py` | `data/processed/` và thống kê, biểu đồ EDA trong `artifacts/` |
| **Modeling / Training** | `python scripts/train.py` | Checkpoints/scalers trong `artifacts/models/` |
| **Evaluation** | `python scripts/evaluate.py` | Bảng metrics và hình đánh giá trong `artifacts/metrics/`, `artifacts/figures/` |
| **Web demo** | `python -m streamlit run app/streamlit_app.py` | Dashboard tương tác |

> [!TIP]
> `scripts/eda.py` đã thực hiện **cả EDA lẫn tiền xử lý**, đồng thời tạo `openaq_cmt8_preprocessed.csv` và `openaq_cmt8_model_ready.csv`. Không cần chạy thêm một lệnh preprocessing riêng.

> [!IMPORTANT]
> `train.py` và `evaluate.py` có thể **ghi đè checkpoints, metrics và biểu đồ hiện có**. Nếu chỉ cần trình diễn web, hãy dùng artifacts đã huấn luyện, không chạy lại toàn bộ pipeline.

## 4. Pipeline xử lý tổng thể

```text
OpenAQ (dữ liệu quan trắc theo giờ)
                │
                ▼
     Tải & gộp CSV dữ liệu gốc
                │
                ▼
      EDA + kiểm tra chất lượng
                │
                ▼
 Tiền xử lý + tạo 7 đặc trưng nhân quả
 (điền xuôi ngắn hạn, rolling 24 giờ,
  nhiệt độ, đặc trưng chu kỳ giờ/tháng)
                │
                ▼
    Chia train / validation / test
             theo thời gian
                │
                ▼
  Persistence / Ridge / RF / XGBoost / LSTM
  + mô hình phân loại theo ngưỡng nghiên cứu
                │
                ▼
      Evaluation & so sánh metrics
                │
                ▼
  Dự báo PM2.5 (t+1) → cảnh báo PM2.5
                │
                ├── NowCast → AQI PM2.5 ước tính
                │
                └── Dashboard Streamlit / SHAP
```

> [!NOTE]
> Dữ liệu đầu vào tại **t** chỉ sử dụng thông tin đến **t**; nhãn hồi quy là PM2.5 quan trắc tại **t+1**. Các chỉ số Macro-F1 hiện có đánh giá **phân mức PM2.5 theo ngưỡng nghiên cứu**, không phải đánh giá trực tiếp AQI NowCast.

## 5. Cấu trúc repository

```text
urban_air_quality_mining/
├── app/                  # Web Streamlit: dự báo, AQI, giải thích
├── scripts/              # Script tải/gộp dữ liệu, EDA, train, evaluate
├── data/
│   ├── raw/              # Dữ liệu gốc
│   └── processed/        # Dữ liệu tiền xử lý và model-ready
├── src/                  # Xử lý dữ liệu và mô hình
├── notebooks/            # Notebook thực nghiệm
├── artifacts/
│   ├── models/           # Checkpoint và scaler
│   ├── metrics/          # Kết quả đánh giá
│   └── figures/          # Hình, biểu đồ
├── reports/              # Tài liệu và báo cáo
└── tests/                # Kiểm thử
```

## 6. Phạm vi ứng dụng

Web hỗ trợ **dự báo trên dữ liệu lịch sử tại CMT8**. Phần Tổng quan/EDA vẫn cho phép xem giai đoạn vị trí trước đó. Heatmap ngày × giờ mô tả diễn biến PM2.5 theo thời gian, **không phải bản đồ nhiệt không gian realtime**.

> [!NOTE]
> Ứng dụng hiển thị **AQI giờ ước tính riêng cho PM2.5** theo phương pháp VN-AQI; đây không phải VN-AQI tổng hợp chính thức của trạm. Thang phân mức nồng độ PM2.5 sử dụng trong Modeling được trình bày riêng.

## 7. Đánh giá và rubric

| Tiêu chí BTL | Tỉ trọng | Bằng chứng cần nộp |
|---|---:|---|
| EDA & Preprocessing | 20% | Thống kê/biểu đồ, phương pháp điền khuyết, ngoại biên, feature engineering |
| Modeling & Tuning | 30% | **Ít nhất 3 thuật toán thực sự chạy**, CV, tuning, bảng so sánh, giải thích thuật toán |
| Demo / UI | 20% | Streamlit hoặc web hoàn chỉnh có nhập dữ liệu và trả kết quả dự báo/phân loại/khuyến nghị |
| Technical Report | 15% | Báo cáo khoa học **15–25 trang**, trích dẫn đầy đủ, minh bạch công cụ AI |
| Presentation & Q&A | 15% | Slide, demo, thuyết trình, trả lời câu hỏi bản chất thuật toán |

## 8. Báo cáo 5 chương

Báo cáo tại [`reports/REPORT.md`](reports/REPORT.md):

1. **Mở đầu**: tính cấp thiết, mục tiêu, phạm vi, phát biểu bài toán.
2. **Cơ sở lý thuyết**: PM2.5/AQI, xử lý chuỗi thời gian, RF/XGBoost/LSTM, các chỉ số đánh giá.
3. **Phương pháp nghiên cứu**: dữ liệu, EDA, preprocessing, thiết kế thí nghiệm, mô hình, AQI, kiến trúc ứng dụng.
4. **Kết quả và thảo luận**: bảng so sánh, biểu đồ, kết quả AQI, ảnh demo, hạn chế.
5. **Kết luận và hướng phát triển đề tài**: đóng góp đã kiểm chứng, hạn chế, phát triển dữ liệu và triển khai.

## 9. Tài liệu tham khảo

1. **OpenAQ**. [Trạm dữ liệu OpenAQ – location 3276359](https://explore.openaq.org/locations/3276359) — nguồn dataset.
2. **Tổng cục Môi trường (2019)**. [Quyết định 1459/QĐ-TCMT – Hướng dẫn tính toán và công bố VN-AQI](https://cem.gov.vn/storage/news_file_attach/QD%201459%20TCMT%20ngay%2012.11.2019%20AQI.pdf) — phương pháp AQI.
3. **World Health Organization (WHO)**. [Personal interventions and risk communication on air pollution](https://www.who.int/news-room/questions-and-answers/item/air-pollution-personal-interventions-and-risk-communication) — tham khảo khuyến nghị sức khỏe.
4. **Streamlit**. [Documentation](https://docs.streamlit.io/) — xây dựng dashboard.
5. **XGBoost**. [Documentation](https://xgboost.readthedocs.io/en/stable/) — mô hình hồi quy và giải thích dự báo.
