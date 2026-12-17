# MSU-LatentAFIS – bản Python 3.12 + ONNX Runtime

Bản chạy được trên Python 3.12 của [MSU Latent AFIS](README_MSU_goc.md) (Michigan State University; bản gốc dùng
TensorFlow 1.3, Python 3.6). Không cần TensorFlow, không cần Boost, chạy trên CPU.

- Mô hình TF1 đã chuyển sang ONNX (`models_onnx/`) và chạy bằng onnxruntime (`extraction/ort_graph.py`).
  Đã so với bản gốc trên TF1.3: minutiae giống hệt, descriptor có cosine = 1,000000, điểm đối sánh trùng 9/9 trên `sample_data`.
- Code trích đặc trưng đã sửa theo API mới của numpy / scipy / scikit-image. Sửa thêm lỗi `descriptor_DR` không ghi tệp
  khi dấu vết không có texture template.
- Bộ đối sánh C++ (`matching/`) dùng `std::filesystem` thay Boost. Sửa hai hàm thiếu `return` (gây segfault với gcc mới)
  và lỗi đọc ngoài mảng khi lấy điểm texture.
- `torch` (bản CPU) chỉ dùng để nạp mô hình giảm chiều descriptor 192 → 96 (`models/dim_reduction`).

## Cài đặt

    # Python 3.12
    python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    # (dùng uv: uv pip install --index-strategy unsafe-best-match -r requirements.txt)

    # bộ đối sánh C++ (cần g++ có OpenMP và Eigen 3)
    sudo apt install g++ libeigen3-dev
    make -C matching                       # Eigen ở chỗ khác: make -C matching EIGEN_INC=/duong/dan/eigen3

## Chạy thử bộ mẫu

    PY=.venv/bin/python ./chay_mau.sh

Lệnh này trích template cho 3 chỉ bản và 3 dấu vết trong `sample_data/`, đối sánh, rồi in điểm ra `ket_qua_mau/scores/`.
Kết quả đúng phải là:

| Dấu vết | bad_rolled | good_rolled | ugly_rolled |
|---|---|---|---|
| bad_latent | **77.148** | 16.548 | 8.907 |
| good_latent | 13.217 | **31.503** | 6.035 |
| ugly_latent | 14.240 | 16.729 | **42.429** |

## Dùng

    export MSU_ORT_THREADS=8 OMP_NUM_THREADS=8 MPLBACKEND=Agg
    # dấu vết (latent), 1 ảnh:
    .venv/bin/python chay.py latent duong/dan/anh.bmp thu_muc_latent_tpl -
    # chỉ bản (rolled), cả thư mục ảnh:
    .venv/bin/python chay.py rolled thu_muc_anh_lan thu_muc_gallery -
    # nhiều dấu vết, mỗi ảnh một tiến trình (tránh rò bộ nhớ); mỗi dòng của danh_sach.txt: "<ảnh>\t<thư mục ra>"
    .venv/bin/python chay_lo_latent.py danh_sach.txt

    # đối sánh
    cd matching
    ./match -c ./codebook_EmbeddingSize_96_stride_16_subdim_6.dat -s /duong/dan/scores/ -g /duong/dan/gallery -ldir /duong/dan/latent_tpl
    # kết quả: scores/<ten_dau_vet>.csv (tệp chỉ bản, điểm). Điểm = minutiae (3 template) + 0.3 × texture.

Đường dẫn mô hình nằm trong `afis.config`. Đường dẫn tương đối được tính từ thư mục gốc repo.

## Giấy phép

MIT, theo bản gốc (xem `LICENSE`). Mô hình là trọng số gốc của MSU, chỉ chuyển định dạng sang ONNX.
