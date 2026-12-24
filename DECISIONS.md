# Các quyết định thiết kế (DECISIONS.md)

Các mục đánh dấu (sửa)/(mới) thay thế phiên bản trước của cùng quyết định.

1. **(giữ) Mô hình sinh dữ liệu mặc định:** sóng cầu chính xác (`mode="exact"`), $|a_n| = 1$.
   Biến thiên biên độ, Fresnel, ghép nối anten, sai số vị trí chỉ bật trong thí nghiệm độ bền vững (F8)
   qua các tham số của `simulate_echo`.

2. **(giữ) K biết trước** trong mọi hình. MDL chỉ có 1 bảng nhỏ.

3. **(sửa) Tiêu chí tách được (`is_resolved`) tính theo đơn vị ô** trong toạ độ chuẩn hoá
   $u=\cos\theta$, $w = 1/r$; ô góc $2/N$, ô khoảng cách `cell_w(90°)` (coherence 0.5, đo bằng số):
   (i) đúng K ước lượng; (ii) sau ghép Hungarian (khoảng cách Euclid theo ô), với mỗi mục tiêu k:
   $|\hat u-u_k| < \mathrm{sep}_{u,k}/2$ và $|\hat w-w_k| < \mathrm{sep}_{w,k}/2$,
   với sep là độ tách tới láng giềng gần nhất theo trục đó; trục có độ tách 0 dùng ngưỡng 0.5 ô.
   B0 (không có khoảng cách) được chấm theo trục u (`axes=("u",)`) để công bằng.

4. **(sửa) Lưới B1 theo ô với hệ số lấy mẫu dày ov = 8** trên cả hai trục (bỏ quy tắc μ = 0.95:
   ở N = 129 nó cho bước ≈ 3 m tại 10 m, sàn lưới lớn hơn √CRB hàng chục lần).
   Thêm **B1-r** = B1 + tinh chỉnh liên tục hàm MUSIC (Nelder–Mead trong (u, w)), để so sánh với P1
   cô lập hiệu ứng của *hàm chi phí* chứ không phải của *lưới*. Trong thí nghiệm, lưới được dịch
   lệch khỏi mục tiêu (mục tiêu không nằm trên điểm lưới).

5. **(mới) Cấu hình thí nghiệm phân giải:** N = 257, **T = 512** (≈ 2N; T = 256 < N không hợp lệ),
   X = `orth` (XXᴴ/T = (P/N)I chính xác), `configs/resolution.yaml`.
   SNR = SNR mỗi phần tử, mỗi snapshot của echo (spec §1.3). Báo cáo nêu kèm
   SNR tích luỹ ≈ SNR + 10·log10(N·T) (≈ +51 dB ở N = 257, T = 512).

6. **(mới) Pha β ngẫu nhiên đều, rút mới mỗi lần thử.** Trị riêng tín hiệu nhỏ nhất và CRB của cặp
   gần nhau phụ thuộc mạnh vào pha tương đối (SRL thay đổi tới ~16 dB theo pha). SRL báo cáo trung vị theo pha.

7. **(mới) Quy ước góc giữ theo trục mảng** ($\theta=90°$ là broadside). Khi so với B3/khảo sát
   (góc tính từ pháp tuyến $\theta_b$): $\theta = 90° - \theta_b$, $u = \cos\theta = \sin\theta_b$.
   B3 dùng M = 512 (chẵn) → ta dùng N = 513.

8. **(mới) P1 = khởi tạo kiểu B3 → AP-DML → joint DML dùng X đã biết** (β tách đóng; thống kê đủ
   $Q = YX^H$). Cổng quyết định baseline (việc #15) chọn **đi tiếp** hướng này: nguyên mẫu ML known-X tách được
   cặp cùng góc 0.5 ô ở −20 dB (P_res = 1.0) trong khi B1-r cần ≈ +10 dB.

9. **(mới) Dải quét F4/F5:** độ tách Δ ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2} ô;
   SNR ∈ {−30, −10, +10} dB; r₀ = 10 m; θ ∈ {90°, 60°} (F4), θ = 90° (F5).
   Căn cứ: `results/srl_calibration.csv` và `results/gate_baseline.json`.

10. **(mới) Monte-Carlo:** seed theo `SeedSequence(seed).spawn(n)` (bit-exact với mọi `n_jobs`);
    chạy nhanh 40–50 lần, bản cuối 200–300 lần kèm khoảng tin cậy Wilson 95%.

11. **(mới) Cài đặt B3** (`estimators/b3_fft.py`, theo arXiv:2411.15532), có ba điểm khác bài gốc, đều làm baseline mạnh hơn hoặc mới chạy được trong near-field:
    (i) cụm góc = vùng liên thông của phổ FFT trên ngưỡng toàn cục (mức nền 20% + 6 dB, hoặc max − 25 dB khi khử nhiễu). Chọn theo từng đỉnh thất bại vì phổ trường xa của mục tiêu gần là một "cao nguyên" gợn sóng;
    (ii) tập khoảng cách lấy theo max của beamforming trên các góc trong cụm, thay vì giao của hai biên (rò rỉ từ cụm bên cạnh làm sai);
    (iii) bước 1–2 dùng R̃ = U_s(Λ_s − σ̂²)U_sᴴ, vì R̂ thô làm B3 hỏng 100% ở −20 dB.
    Lưới bước 3 là lưới (u, w) ov = 8 (bài dùng 0.1° × 0.2 m). Không tinh chỉnh ngoài lưới, giữ đúng như bài.

12. **(mới) Chi tiết P1** (`estimators/p1.py`):
    (A) B3;
    (B) tập ứng viên = lưới ov 2 trên các hộp của B3 ∪ cửa sổ ±2 ô (ov 4) quanh các ước lượng B3;
    (C) AP-DML (khởi tạo tuần tự + các vòng lặp), sau đó một lượt AP trên cửa sổ ±1 ô, ov 8;
    (D) L-BFGS-B ghép chung, giới hạn ±1 ô.
    Hàm chi phí f = 1 − bᴴM⁻¹b / ‖Y‖², với b_k = a_kᴴ Q a_k*, M_kl = T(a_kᴴa_l)(a_lᵀR_x a_k*), Q = YXᴴ.

13. **(mới) Phạm vi tìm kiếm khi so sánh:** B3 và P1 tìm trên toàn miền r ∈ [3, 60] m, θ ∈ [30°, 150°]. B1/B1-r tìm trên một dải góc hẹp quanh mục tiêu (để giới hạn chi phí); cách này có lợi cho B1, và cần ghi rõ khi báo cáo thời gian chạy (F7).

14. **(mới) Chi tiết P2** (`estimators/cs.py`):
    - Từ điển (u, w) chính xác với **cs_mu = 0.8** (mặc định mới, thay 0.5).
    - Giảm chiều ℓ1-SVD (T → K).
    - Chọn atom bằng SOMP, hoặc M-SBL với luật cập nhật MacKay (cắt tỉa atom có γ < 10⁻⁴·max). Chọn đỉnh SBL: top-K theo γ, chỉ bỏ các atom gần trùng (μ ≥ cs_mu + 0.1) với atom đã chọn.
    - Tinh chỉnh dùng chung tầng tinh chỉnh của P1 trên hàm chi phí known-X: AP-DML trên các hộp ứng viên ±1.5 ô (4 điểm/ô) quanh các atom đã chọn, rồi L-BFGS ghép chung (giới hạn ±1 ô). Bước AP được thêm sau lượt chạy F4 ở θ = 60°: khi giá đỡ trên lưới chưa tách (2 atom cùng nằm giữa hai mục tiêu theo w, lệch nhau theo u), L-BFGS một mình gom cả hai về một điểm, làm P_res không đơn điệu theo độ tách (SOMP 0.46 ở 1 ô so với 0.70 ở 0.5 ô, +10 dB). Hệ quả: P1 và P2 chỉ khác nhau ở tầng thô (B3 so với từ điển thưa), phép so sánh tách bạch được vai trò của tầng thô.
    - σ² của SBL ước lượng bằng trung bình các trị riêng nhiễu **khác 0** của YYᴴ/T, nhân min(N, T)/N. Khi T < N có N − T trị riêng bằng 0 và năng lượng nhiễu Nσ² dồn vào T trị riêng; bản đầu lấy cả các trị riêng 0 nên σ² ≈ 0 và SBL hỏng ở F8c, T = 64 (P_res 0.00, sau khi sửa 1.00).

15. **(mới) Thí nghiệm chính:** N = 257, T = 512 (riêng F8c thay đổi T), pha β ngẫu nhiên.
    - F4/F5: 200 lần MC (F4 ở θ = 60°: 100 lần).
    - F6: 200 lần; F8: 100 lần; F7: 5 lần mỗi N, chạy tuần tự để đo thời gian.
    - B3, P1, SOMP, SBL tìm trên toàn miền; B1-r dùng cửa sổ cục bộ (ROI) quanh cặp mục tiêu, trừ F7 (lưới toàn miền).
    - F8d (lệch mô hình) dùng cặp 0.3 ô ở +10 dB thay cho 1 ô ở 0 dB: ở 1 ô, 0 dB mọi thuật toán đều đạt 1.00 với mọi loại lệch, panel không cho thông tin. Ở 0.3 ô, +10 dB, khi mô hình đúng P1/SOMP/SBL ≈ 1 và B1-r/B3 ≈ 0.1 (F4), nên đo được lệch mô hình làm mất bao nhiêu khả năng siêu phân giải.

16. **(mới) Tinh chỉnh B1-r bị giới hạn trong hình chữ nhật bao lưới tìm kiếm** (cộng với giới hạn ±1 ô sẵn có). Trước đó, đỉnh nằm ở mép xa của lưới ROI (w ≈ 0.011) có thể trượt tới w → 0⁺, cho r ≈ 10⁷ m và làm RMSE(r) của B1-r trong F6 vô nghĩa. P_res không đổi: điểm nằm ngoài lưới đã cách cặp mục tiêu ≥ 3 ô nên vốn bị tính là không tách. Chỉ chạy lại các hình có RMSE (F2, F6).

17. **(mới) Code freeze (việc #35, 03/12/2026).** Từ mốc này `nfisac/` chỉ nhận sửa lỗi, không thêm tính năng hay đổi tham số mặc định. Trạng thái lúc freeze: 82 test xanh, ruff sạch. Mọi kết quả trong `results/` đều sinh từ code hiện tại, kiểm bằng cách chạy `python -m experiments.run_all --quick` từ cache trống và đối chiếu với lượt chạy đầy đủ. Riêng F1 và F3 được chạy lại sau khi sửa B1-r (#16). `gate_baseline` và `gate_p1` là hồ sơ của hai cổng quyết định nên giữ nguyên, không chạy lại. Sau freeze, mọi lần sửa trong `nfisac/` phải có test hồi quy, phải xoá cache của các hình bị ảnh hưởng và chạy lại các hình đó.

18. **(mới) P1 không còn dừng chương trình khi tinh chỉnh gặp ma trận suy biến (24/12/2026, sửa lỗi sau freeze).** Khi L-BFGS-B kéo hai mục tiêu về cùng một điểm, M suy biến và `np.linalg.solve` ném `LinAlgError`. Lỗi gặp 1 lần ở thí nghiệm X1 (cặp 0.05 ô, r₀ = 30 m), với P1 dùng tầng thô ghép. P1 nay giữ nghiệm của bước AP và ghi `extra["joint"] = {"failed": True}`, giống cách `SparseEstimator` đã làm. Test hồi quy: `test_p1_keeps_ap_estimate_when_refinement_is_singular`. Không phải chạy lại hình nào: nhánh mới chỉ chạy khi có lỗi, mà F1–F8 đều đã chạy hết không gặp lỗi.

19. **(mới) Thí nghiệm mở rộng X1–X6 nằm ngoài `nfisac/`.** Mã ở `experiments/ext/` và `experiments/x*.py`, kết quả ở `results/ext/`, không thuộc `run_all`.
    - X1, X2 dùng lại `trial_algos` của F4; điểm N = 257, r₀ = 10 m lấy từ cache F4. Ngưỡng nội suy theo log(độ tách) tại P_res = 0.9.
    - X2 đo theo Δ(1/r) vì ở N = 129 cặp mục tiêu trải từ 5.5 đến 55 m, Δr không còn tỉ lệ với Δ(1/r). N = 513 dùng T = 514 (dạng sóng trực giao cần T ≥ N) và chỉ chạy B1-r, SOMP, HYB vì mỗi lần thử mất khoảng 1 phút.
    - Không có N = 65: ở 10 m, cặp từ khoảng 0.4 ô trở lên đã ra ngoài vùng tìm kiếm 60 m.
    - P1 có thể kẹt ở cực trị địa phương của AP (r₀ = 5 và 20 m, +10 dB: P_res 0.87–0.88 ở 0.3 ô, HYB 1.00). Giữ nguyên P1 trong `nfisac/` vì sửa sẽ làm đổi F2–F8.
