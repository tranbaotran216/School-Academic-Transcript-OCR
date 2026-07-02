# Dự án OCR Học Bạ Việt Nam & Công cụ gán nhãn (Pic Labeler)

Dự án này tập trung vào việc số hóa và nhận dạng ký tự quang học (OCR) các tài liệu Học bạ học sinh Việt Nam. Dự án bao gồm các mô hình huấn luyện, đánh giá hiệu năng OCR (sử dụng PaddleOCR và VietOCR) cùng với một công cụ Web trực quan giúp gán nhãn dữ liệu hình ảnh nâng cao (`pic-labeler`) tích hợp tự động phát hiện ô bảng.

---

## 🌟 Highlights của Dự án

1. **Pipeline OCR Tối ưu cho Tiếng Việt**:
   - **Phát hiện văn bản (Text Detection)**: Sử dụng thuật toán DB (Differentiable Binarization) trong framework PaddleOCR để định vị vùng văn bản chính xác, kết hợp cơ chế padding giúp tăng chất lượng nhận diện biên.
   - **Nhận dạng văn bản (Text Recognition)**: Sử dụng VietOCR dựa trên kiến trúc Transformer OCR (kết hợp CNN trích xuất đặc trưng và Transformer giải mã chuỗi ký tự), tối ưu riêng cho tiếng Việt viết tay và in ấn trên học bạ.
2. **Công cụ gán nhãn thông minh (Pic Labeler)**:
   - Giao diện Web hiện đại viết bằng **React + Vite + TypeScript**, hỗ trợ vẽ bounding boxes, kéo thả tọa độ trực quan.
   - **Auto Detect Cells**: Tích hợp backend Python chạy mô hình **PaddleOCR Table Recognition V2** để tự động phân tích cấu trúc bảng và đề xuất các ô (cells) cần gán nhãn, giúp tiết kiệm 80% thời gian gán nhãn thủ công.
3. **Thực nghiệm & Tinh chỉnh (Fine-tuning)**:
   - Các thực nghiệm đánh giá chi tiết được lưu trong thư mục `seminar/` và `old_code/` với các kịch bản tinh chỉnh trọng số (fine-tune) PaddleOCR và VietOCR trên tập dữ liệu học bạ thực tế.

---

## 🛠️ Hướng dẫn Chạy Demo

Hệ thống demo bao gồm hai phần chính: **Frontend Web Giao diện** và **Backend Python Auto-Detect**.

### 1. Khởi động Backend Auto-Detect Cells
Backend cung cấp API nhận dạng các ô bảng từ ảnh sử dụng PaddleOCR.

**Yêu cầu**: Python 3.8+ (khuyên dùng Anaconda hoặc venv).

```powershell
# Di chuyển vào thư mục backend
cd pic-labeler/backend

# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo (Windows PowerShell)
.venv\Scripts\activate

# Cài đặt các gói phụ thuộc cơ bản
pip install -r requirements.txt

# Cài đặt PaddleOCR với tùy chọn doc-parser
pip install "paddleocr[doc-parser]"

# Chạy backend server (mặc định cổng 8000)
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
> **Lưu ý**: Backend sẽ tự động phát hiện GPU (`gpu:0`) để tối ưu tốc độ xử lý nếu có cài đặt CUDA, hoặc bạn có thể cấu hình thông qua biến môi trường `PADDLE_DEVICE`.

---

### 2. Khởi động Giao diện Web (Pic Labeler)
Giao diện giúp người dùng tải ảnh lên, xem các đề xuất bounding boxes từ backend và chỉnh sửa nhãn.

**Yêu cầu**: Đã cài đặt [Node.js](https://nodejs.org/) hoặc [Bun](https://bun.sh/).

```powershell
# Di chuyển vào thư mục pic-labeler
cd pic-labeler

# Cài đặt các thư viện frontend
npm install  # Hoặc "bun install" nếu sử dụng Bun

# Chạy server phát triển (Development server)
npm run dev
```

Sau khi chạy lệnh trên, truy cập đường dẫn hiển thị trên terminal (thường là `http://localhost:5173`) để sử dụng giao diện gán nhãn. Sử dụng nút **"Auto Detect Cells"** trên giao diện để gọi API backend tự động phát hiện ô.

---

### 3. Chạy Thử nghiệm OCR Trực tiếp (Script & Notebook)
Để chạy nhận diện OCR trên một ảnh đơn lẻ bằng dòng lệnh:

```powershell
# Di chuyển vào thư mục vietnamese-ocr
cd vietnamese-ocr

# Cài đặt thư viện
pip install -r requirement.txt

# Thực hiện dự đoán OCR trên file ảnh
python predict.py --img path/to/image.jpg --output path/to/output_image.jpg
```

Để thử nghiệm từng bước, phân tích lỗi hoặc trực quan hóa kết quả chi tiết, bạn có thể chạy file Jupyter Notebook:
- [predict.ipynb](vietnamese-ocr/predict.ipynb): Trực quan hóa từng bước nhận diện.
- [colab_paddle.ipynb](vietnamese-ocr/colab_paddle.ipynb): Huấn luyện và kiểm thử trên Google Colab.

---

## 📂 Sơ đồ Thư mục Dự án

```text
cs338/
├── pic-labeler/              # Công cụ gán nhãn ảnh (React + Vite)
│   ├── src/                  # Mã nguồn React Frontend
│   ├── backend/              # Backend Python (FastAPI + PaddleOCR V2)
│   └── package.json          # File cấu hình thư viện Node.js
├── vietnamese-ocr/           # Mã nguồn pipeline OCR chính
│   ├── predict.py            # Script chạy suy luận OCR
│   └── vietocr/              # Thư viện VietOCR Transformer
├── seminar/                  # Các tài liệu nghiên cứu, slides báo cáo & code tinh chỉnh
├── old_code/                 # Các notebook thử nghiệm cũ
├── visualization/            # Ảnh trực quan hóa sơ đồ kiến trúc & pipeline
└── README.md                 # Hướng dẫn sử dụng chính (File này)
```
