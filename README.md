# nfisac: Siêu phân giải nhiều mục tiêu trong Near-Field ISAC (XL-MIMO)

Thư viện Python và bộ thí nghiệm phục vụ nghiên cứu ước lượng tham số (khoảng cách $r$, góc $\theta$) cho các hệ thống ISAC dựa trên mảng anten cực lớn (XL-MIMO).

Quyết định thiết kế: [DECISIONS.md](DECISIONS.md).

## Kết quả chính

Toàn bộ là mô phỏng. Cấu hình chung: mảng ULA N = 257 phần tử, 28 GHz, d = λ/2 (khẩu độ 1.37 m, khoảng Rayleigh 351 m), T = 512 snapshot, dạng sóng X trực giao và đã biết, K đã biết, mô hình vector lái chính xác (spherical), pha phản xạ β ngẫu nhiên mỗi lần thử. SNR tính theo phần tử, theo snapshot. Độ tách đo bằng **ô phân giải**: ô góc Δu = 2/N (≈ 0.45° ở broadside), ô khoảng cách Δw = 0.0275 m⁻¹ với w = 1/r (≈ 2.75 m tại r = 10 m).

| Ký hiệu | Phương pháp | Dùng X? |
|---|---|---|
| B1-r | 2D-MUSIC trên lưới mịn (8 điểm/ô) + tinh chỉnh liên tục Nelder–Mead | không (mù) |
| B3 | FFT-MUSIC (FFT góc → beamforming khoảng cách → MUSIC cục bộ) | không |
| **P1** | B3 khởi tạo → AP-DML → DML ghép chung trên hàm chi phí known-X | có |
| **SOMP / SBL** (P2) | Từ điển miền cực (μ = 0.8) + ℓ1-SVD, chọn atom bằng SOMP hoặc M-SBL, rồi cùng tầng tinh chỉnh known-X với P1 | có |

**1. Siêu phân giải (F4, F5).** Độ tách nhỏ nhất (ô) để P_res ≥ 0.9, hai mục tiêu quanh r₀ = 10 m, 200 lần thử mỗi điểm. SRL là giới hạn thống kê suy ra từ CRB. Dấu – nghĩa là không đạt ở độ tách nào tới 2 ô.

| | SNR | SRL | B1-r | B3 | **P1** | SOMP | SBL |
|---|---|---|---|---|---|---|---|
| F4: cùng góc θ = 90°, tách theo khoảng cách | −30 dB | 0.24 | – | – | **0.7** | – | – |
| | −10 dB | 0.076 | 1.0 | 1.0 | **0.3** | 0.3 | 0.3 |
| | +10 dB | 0.024 | 0.5 | 0.5 | **0.1** | 0.1 | 0.1 |
| F5: cùng khoảng cách r = 10 m, tách theo góc | −30 dB | 0.16 | – | – | **0.5** | – | – |
| | −10 dB | 0.052 | 0.7 | 0.7 | **0.2** | 0.2 | 0.2 |
| | +10 dB | 0.020 | 0.5 | 0.5 | **0.1** | 0.2 | 0.1 |

Các phương pháp dùng X tách được cặp gần hơn MUSIC/B3 khoảng 3–5 lần. Ở +10 dB, P1 tách hai mục tiêu cùng hướng cách nhau 0.1 ô, tức ≈ 0.27 m tại 10 m. Ở −30 dB chỉ còn P1 tách được: ở mức SNR này tín hiệu nằm dưới ngưỡng phát hiện phổ của Y, nên mọi phương pháp dựa trên không gian con của Y (MUSIC, B3, ℓ1-SVD) đều không thấy mục tiêu. Lệch khỏi broadside (F4 ở θ = 60°), mọi ngưỡng tăng và P1 giữ ổn định nhất.

**2. Độ chính xác so với CRB (F2, F6).** Tỉ số RMSE(r)/√CRB (1.0 = đạt cận).

| | SNR | B1-r | B3 | **P1** | SOMP / SBL |
|---|---|---|---|---|---|
| F2: 1 mục tiêu (15 m, 60°) | −35 dB | 25 | 20 | **1.03** | – |
| | −10 dB | 1.47 | 4.5 | **0.96** | – |
| F6: cặp cách 0.5 ô (θ = 90°, 10 m) | −25 dB | 35 | 18 | **1.06** | 18 / 28 |
| | −10 dB | 59 | 41 | **0.96** | 0.96 / 0.96 |
| | +10 dB | 13 | 30 | **0.98** | 0.98 / 0.98 |

- Với một mục tiêu, P1 đạt CRB từ −35 dB, tức ngưỡng SNR thấp hơn MUSIC khoảng 15 dB. Ở vùng SNR cao, B1-r dừng ở ≈ 1.47·√CRB vì MUSIC chỉ dùng vector lái phía thu.
- Với cặp mục tiêu dưới một ô, P1 đạt CRB từ −25 dB, SOMP/SBL từ −20 dB. MUSIC/B3 thường gộp hai mục tiêu thành một nên sai số lớn hơn CRB hàng chục lần.
- CRB chéo khối, tức bỏ qua tương tác giữa hai mục tiêu, thấp hơn CRB đầy đủ khoảng 4 lần theo r. Bỏ qua tương tác thì đánh giá quá lạc quan; P1 bám đúng CRB đầy đủ.

**3. Độ phức tạp (F7).** Thời gian một lần ước lượng (trung vị, chạy tuần tự trên CPU) khi tìm trên toàn miền 3–60 m × 30–150°.

| N | Lưới B1 | Từ điển P2 | B1-r | B3 | **P1** | SOMP | SBL |
|---|---|---|---|---|---|---|---|
| 129 | 22 375 điểm | 1 304 atom | 25 ms | 27 ms | **51 ms** | 29 ms | 103 ms |
| 257 | 167 508 | 9 596 | 0.94 s | 0.14 s | **0.21 s** | 0.09 s | 0.39 s |
| 513 | 1 301 496 | 75 065 (616 MB) | 14.4 s | 1.66 s | **2.30 s** | 0.55 s | 6.70 s |

Cả lưới và từ điển đều tăng ∝ N³. Ở N = 513, P1 chỉ chậm hơn B3 1.4 lần nhưng nhanh hơn B1-r 6 lần. SOMP chạy nhanh nhất, nhưng phải dựng trước từ điển 616 MB (28 s) và giữ trong RAM.

**4. Độ bền vững (F8)**, P_res, 100 lần thử mỗi trường hợp.
- **Chỉ phát một búp truyền thông** (R_x hạng 1, các tiếng vọng kết hợp với nhau): B1-r 0.08, P1 0.74, SBL 0.82. Hàm chi phí known-X không cần R_x đủ hạng. Ĝ = YXᴴ(XXᴴ)⁻¹ không tồn tại khi XXᴴ suy biến.
- **Mục tiêu yếu hơn 20 dB cạnh mục tiêu mạnh**: B1-r/B3 0.00, P1 0.74, SOMP/SBL 1.00. Đây là trường hợp duy nhất P2 tốt hơn P1, vì tầng thô B3 của P1 bỏ sót mục tiêu yếu.
- **Ít snapshot** (X Gauss, cặp 0.5 ô): khi T tăng từ 64 lên 1028, B1-r chỉ tăng từ 0.08 lên 0.47, còn các phương pháp known-X đạt ≥ 0.99 ngay từ T = 64 < N.
- **Lệch mô hình trong dữ liệu** (Fresnel, biên độ 1/rₙ, ghép nối giữa anten, sai vị trí 0.05λ), cặp 0.3 ô, +10 dB: các phương pháp known-X giữ ≥ 0.98.

**F3.** Ba mục tiêu cùng góc (10, 25, 40 m) ở 0 dB: MUSIC trường xa (B0) 0.00, B1-r 0.37, B3 0.30, P1 1.00.

Mọi con số chính có trong `results/summary.csv` sau khi chạy. Hình được sinh vào `results/figs/` và không đưa lên git (xem mục dưới).

## Cài đặt

```bash
pip install -e ".[dev]"
```

## Kiểm thử

```bash
pytest -q          # 120 test, ~30 s
ruff check .
```

## Tái lập kết quả

**Môi trường đã kiểm:** Python 3.10, numpy 2.2.6, scipy 1.15.3, matplotlib 3.10.9; macOS arm64 (Apple M1 Pro, 10 lõi, 16 GB RAM). Các thí nghiệm Monte-Carlo dùng mọi lõi. F7 chạy tuần tự để đo thời gian; ở N = 513, riêng từ điển của P2 đã chiếm 616 MB.

```bash
pip install -e ".[dev]"
pytest -q                                 # kiểm tra cài đặt
python -m experiments.run_all --quick     # mọi hình, ít lần thử (~28 phút) -> results/quick/
python -m experiments.run_all             # mọi hình, số lần thử như báo cáo (~4 giờ) -> results/
```

Các tuỳ chọn khác của `run_all`:

```bash
python -m experiments.run_all --only F4,F6     # chỉ một số hình: F1 SRL F2 F3 F4 F5 F4-60 F6 F7 F8
python -m experiments.run_all --summary-only   # chỉ dựng lại summary.csv từ kết quả có sẵn
```

**Đầu ra** (trong `results/`, hoặc `results/quick/` với `--quick`):
- `figs/*.png`: các hình.
- `*.json`, `*.csv`: số liệu của từng hình.
- `summary.csv`: con số chính của mọi hình, dạng dài: figure, case, algo, metric, value. Ô trống nghĩa là không đạt trong dải quét hoặc không áp dụng.
- `logs/<hình>.log`: log của từng hình.
- `cache/`: kết quả Monte-Carlo, mỗi điểm một file `.npz`.

**Bản `--quick`** dùng 20 lần thử mỗi điểm (F7: 2 lần) và quét F4/F5 ở 5 trong 9 độ tách. Nó cho cùng xu hướng nhưng nhiễu hơn, và không bao giờ ghi đè bản đầy đủ. Các con số trong báo cáo lấy từ bản đầy đủ.

**Tính tất định.** Mỗi hình có một seed cố định: F2 10, F3 30, F4/F5 40, F6 50, F7 60, F8 80. Lần thử thứ i dùng `SeedSequence(seed).spawn(n)[i]`. Vì vậy kết quả trùng bit với mọi số worker, và 20 lần thử của bản quick chính là 20 lần thử đầu của bản đầy đủ. Đây là cách đã kiểm code freeze. Riêng thời gian chạy (F7, cột thời gian) phụ thuộc máy.

**Cache.** Khoá cache là hash của tham số, không gồm code. Nếu sửa code trong `nfisac/` hoặc trong hàm trial, phải xoá `results/cache/` (hoặc các file `<tag>_*.npz` của hình bị ảnh hưởng) trước khi chạy lại; nếu không, kết quả cũ sẽ được dùng lại.

**Chạy lâu trên laptop:** khi máy ngủ, tiến trình dừng theo. `caffeinate -i` chỉ chặn ngủ khi máy rảnh, không chặn được ngủ do gập nắp, nên cần để nắp mở và cắm sạc:

```bash
caffeinate -i python -m experiments.run_all
```

**Chạy từng hình** (thời gian của lượt đầy đủ, 10 lõi):

| Hình | Lệnh | Thời gian |
|---|---|---|
| F1 phổ MUSIC + tái tạo ca N = 65 | `python -m experiments.e0_sanity` | ~5 s |
| SRL từ CRB → dải quét | `python -m experiments.srl_calibration` | ~20 s |
| F2 RMSE theo SNR, 1 mục tiêu | `python -m experiments.e1_rmse_snr` | ~9 phút |
| F3 3 mục tiêu cùng góc | `python -m experiments.e2_three_targets --snr 0` | ~1 phút |
| F4 P_res theo Δw, θ = 90° | `python -m experiments.e3_resolution --axis range --theta 90` | ~1 giờ |
| F5 P_res theo Δu, θ = 90° | `python -m experiments.e3_resolution --axis angle --theta 90` | ~1.1 giờ |
| F4 phụ, θ = 60° | `python -m experiments.e3_resolution --axis range --theta 60 --trials 100` | ~35 phút |
| F6 RMSE cặp gần so với CRB | `python -m experiments.e5_rmse_pair` | ~20 phút |
| F7 thời gian theo N (tuần tự) | `python -m experiments.e6_complexity` | ~3 phút |
| F8 độ bền vững | `python -m experiments.e8_robustness` | ~12 phút |

**Thí nghiệm mở rộng (sau code freeze).** Kết quả ghi vào `results/ext/`, không thuộc `run_all`. Mã nằm ở `experiments/ext/`, chỉ dùng `nfisac` chứ không thêm tính năng vào đó.

| Thí nghiệm | Lệnh | Thời gian |
|---|---|---|
| X1 ngưỡng tách theo r₀ (H1) | `python -m experiments.x1_sweep --mode r0` | ~45 phút |
| X2 ngưỡng tách theo N (H5) | `python -m experiments.x1_sweep --mode N --jobs 4` | ~3 giờ (N = 513) |
| X3 ghép tầng thô B3 ∪ SOMP | `python -m experiments.x3_extensions --part hybrid --trials 200` | ~10 phút |
| X4 ước lượng K trên hàm DML | `python -m experiments.x3_extensions --part order` | ~20 phút |
| X5 clutter và trừ nền | `python -m experiments.x3_extensions --part clutter` | ~10 phút |
| X6 mảng phẳng 32 × 32 | `python -m experiments.x6_upa` | ~10 phút |

Hai cổng quyết định `experiments.gate_baseline` và `experiments.gate_p1` là hồ sơ lịch sử của quá trình chọn hướng. Chúng không thuộc `run_all`.

## Demo tương tác (bảo vệ)

```bash
pip install -e ".[demo]"          # streamlit, plotly
streamlit run demo/app.py         # chạy từ thư mục gốc, mở http://localhost:8501
```

- **Tab 1, hội tụ chùm trường gần.** So sánh chùm hội tụ a(r₀, θ₀) với chùm lái trường xa a_far(θ₀), theo (θ, r) hoặc (x, y). Vùng hội tụ −6 dB đo trực tiếp được đặt cạnh vùng dự đoán từ `cell_w`, cùng giới hạn hội tụ 1/cell_w và Υ tại tiêu điểm.
- **Tab 2, ước lượng trực tiếp.** Một lần thử với cặp F4/F5 hoặc 1–4 mục tiêu tuỳ chỉnh. Chạy B1-r, B3, P1, SOMP, SBL trên cùng dữ liệu. Nền là hàm chi phí known-X cho một mục tiêu hoặc phổ MUSIC 2D. Kèm vùng chấp nhận của `is_resolved` và bảng sai số, √CRB, thời gian.
- **Tab 3, kết quả Monte-Carlo.** Đọc lại F2–F8 từ `results/` (hoặc `results/quick/`) thành biểu đồ tương tác có khoảng tin cậy Wilson và bảng số. Phía trên là bốn luận điểm (siêu phân giải, hiệu suất, độ phức tạp, bền vững), tính lại từ chính các file đó.
- **Tab 4, kiểm chứng lý thuyết.** Nút chạy lại 12 test lý thuyết, hoặc toàn bộ test, ngay trên máy. Có các số đối chiếu và hình tỉ lệ theo N, Υ(r) từ `results/verify_theory.json`. Bảng giả thuyết H1–H7 có kết luận và bằng chứng lấy từ file kết quả. Cuối cùng là năm lưu ý khi đọc kết quả.

Demo chỉ gọi `nfisac` và các hàm dựng trong `experiments/common.py`, không cài lại thuật toán. Phần tính toán nằm ở `demo/core.py` (tab 1–2) và `demo/results.py` (tab 3–4), có test trong `tests/test_demo_core.py` và `tests/test_demo_results.py`. Tab 3–4 cần đã chạy `run_all` và `experiments.verify_theory`; nếu thiếu file, trang báo lệnh cần chạy. Tab 2 là **một** mẫu ngẫu nhiên, không thay cho số Monte-Carlo của F4–F6. Nên chạy với N = 257 trở xuống; lần chạy đầu mất vài giây để dựng lưới và từ điển.

### Bản HTML (không cần server)

Mở `web/index.html` bằng trình duyệt. Trang gồm năm mục giống Streamlit, thêm mô phỏng 3D: trạm gốc phát, người đứng ở các vị trí khác nhau, xem công suất thu, độ lợi mảng, echo và SINR khi phục vụ nhiều người. Dữ liệu của các mục còn lại được tạo bằng `python -m web.export_data`. Chi tiết ở [web/README.md](web/README.md).

## Cấu trúc thư mục

- `nfisac/`: mã nguồn thư viện
  - `config.py`: dataclass cấu hình (`ArrayCfg`, `Target`, `ProjectCfg`), nạp YAML
  - `geometry.py`: vector lái (exact, Fresnel, far-field, vị trí anten tuỳ chọn), đạo hàm, coherence, đổi (r,θ)↔(u,w)
  - `signal.py`: dạng sóng (`iso`, `beam`, `mix`, `orth`, `streams`), echo monostatic có hook lệch mô hình
  - `crb.py`: FIM, CRB đa mục tiêu, PEB, CRB theo (u,w), CRB của độ tách (SRL), CRB chéo khối
  - `grids.py`: ô phân giải đo bằng số (`cell_u`, `cell_w`), lưới (u,w) theo ô, lưới cục bộ (ROI),
    từ điển miền cực `polar_dictionary`
  - `spectrum.py`: phổ MUSIC/Capon theo khối, cache vector lái lưới
  - `peaks.py`: tìm K đỉnh 1D/2D
  - `mdl.py`: ước lượng số mục tiêu (MDL)
  - `estimators/`: B0 `MusicFarField`, B1/B1-r `Music2D` (tuỳ chọn `preproc="ls"` dùng Ĝ), B2 `Capon2D`,
    B3 `FFTMusic`, **P1** (`p1.py` = B3 → AP-DML → DML ghép chung known-X; `refine_dml.py`, `ap_dml.py`),
    `ls_channel` (Ĝ), **P2** `SparseEstimator` (`cs.py`: SOMP / M-SBL trên từ điển miền cực, ℓ1-SVD,
    tinh chỉnh known-X dùng chung với P1)
  - `metrics.py`: ghép Hungarian theo ô, `is_resolved`, P_res + Wilson CI, RMSE
  - `mc.py`: Monte-Carlo song song, seed theo trial, cache `.npz`
- `configs/`: `default.yaml` (N=129), `resolution.yaml` (N=257, T=512)
- `experiments/`: kịch bản thí nghiệm (mỗi file = một hình); `experiments/ext/`: phần mở rộng (`hybrid.py`, `kdml.py`, `clutter.py`, `upa.py`)
- `demo/`: demo Streamlit (`app.py` tab 1–2, `tabs_results.py` tab 3–4, `core.py` và `results.py` phần tính toán, `ui.py` màu và kiểu hình)
- `tests/`: pytest
