# Demo HTML (không cần server)

Mở trực tiếp `web/index.html` bằng Chrome, Edge, Firefox hoặc Safari 15+. Trang chạy được khi không có mạng và không cần Python lúc trình chiếu.

| Mục | Nội dung | Tính ở đâu |
|---|---|---|
| Tổng quan | Bài toán, bốn kết quả chính, cấu hình | `data/nf_data.js` |
| Mô phỏng 3D | Trạm gốc N phần tử và người đứng trước trạm. Bản đồ công suất thu hoặc độ lợi mảng; bảng công suất, SNR, echo của từng người; SINR khi phục vụ nhiều người (MRT/ZF, mô hình sóng cầu hoặc sóng phẳng) | Tính trực tiếp trong trình duyệt (`js/physics.js`, bản đồ trên GPU) |
| Ước lượng | 18 lần thử đã tính sẵn: cặp mục tiêu cùng góc hoặc cùng khoảng cách, Δ = 0,3 / 0,5 / 1 ô, SNR −20 / −10 / +10 dB | `data/nf_data.js` |
| Kết quả Monte-Carlo | F2–F8 vẽ tương tác | `data/nf_data.js` |
| Kiểm chứng lý thuyết | 12 test lý thuyết, các số đối chiếu, giả thuyết H1–H7 | `data/nf_data.js` |

Mở thẳng một kịch bản 3D: `index.html#sim?preset=depth`. Các kịch bản có sẵn là `depth`, `angle`, `close`, `small`, `far` và `multi`.

## Tạo lại dữ liệu

Sau khi chạy `python -m experiments.run_all` và `python -m experiments.verify_theory`:

```bash
python -m web.export_data              # kết quả + 18 lần thử ước lượng (~1 phút)
python -m web.export_data --no-trials  # chỉ cập nhật kết quả, giữ các lần thử cũ
```

Script gọi `demo/core.py` và `demo/results.py`, tức là cùng mã với demo Streamlit và báo cáo. Kết quả được ghi vào `data/nf_data.js` dưới dạng `window.NF_DATA = {...}`. Dùng tệp `.js` thay vì `.json` để trang vẫn đọc được khi mở bằng `file://`.

## Mô hình của mô phỏng 3D

Mô phỏng dùng mảng tuyến tính đều, d = λ/2, 28 GHz. Kênh là sóng cầu chính xác: h_n = λ/(4π r_n)·e^(−j2π r_n/λ). Mọi chế độ dùng ‖w‖ = 1, nên tổng công suất phát như nhau. Bản đồ là lát cắt ngang ở độ cao mảng, đúng với mô hình hai chiều của báo cáo. Mô phỏng bỏ qua che chắn giữa người với người, đa đường và hướng tính của phần tử. Các hàm trong `js/physics.js` khớp với `nfisac` tới khoảng 1e−12, đã đối chiếu trên `cell_w`, vùng hội tụ và công suất tại tiêu điểm.

`vendor/` chứa Three.js r147 (giấy phép MIT) để trang chạy offline.
