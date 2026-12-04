# nfisac: Siêu phân giải nhiều mục tiêu trong Near-Field ISAC (XL-MIMO)

Thư viện Python và bộ thí nghiệm phục vụ nghiên cứu ước lượng tham số (khoảng cách $r$, góc $\theta$) cho các hệ thống ISAC dựa trên mảng anten cực lớn (XL-MIMO).

Kế hoạch hiện hành: [KE_HOACH_4_TUAN.md](KE_HOACH_4_TUAN.md). Quyết định thiết kế: [DECISIONS.md](DECISIONS.md).

## Cài đặt

```bash
pip install -e ".[dev]"
```

## Kiểm thử

```bash
pytest -q          # 84 test, ~35 s
ruff check .
```

## Chạy thí nghiệm

Tái lập toàn bộ hình bằng một lệnh:

```bash
python -m experiments.run_all --quick    # mọi hình, ít lần thử (~28 phút, 10 lõi) -> results/quick/
python -m experiments.run_all            # mọi hình, số lần thử như báo cáo (~4 giờ, 10 lõi) -> results/
python -m experiments.run_all --only F4,F6     # chỉ một số hình (F1 SRL F2 F3 F4 F5 F4-60 F6 F7 F8)
python -m experiments.run_all --summary-only   # chỉ dựng lại summary.csv từ kết quả có sẵn
```

Mỗi lượt ghi thêm `summary.csv` (các con số chính của mọi hình, dạng dài: figure, case, algo,
metric, value) và một log cho mỗi hình trong `logs/`. Bản `--quick` không bao giờ ghi đè kết quả đầy đủ.

Hoặc chạy từng hình:

```bash
python -m experiments.e0_sanity          # F1: phổ MUSIC + tái tạo ca N=65       (~5 s)
python -m experiments.srl_calibration    # SRL từ CRB -> chọn dải quét           (~10 s)
python -m experiments.gate_baseline      # cổng baseline + dò P_res của B1/B1-r  (~2 phút, 10 lõi)
python -m experiments.gate_p1            # cổng P1: hiệu suất + P_res sơ bộ      (~4 phút, 10 lõi)
python -m experiments.e1_rmse_snr        # F2: RMSE theo SNR (B1, B1-r, B3, P1)  (~6 phút, 10 lõi)
python -m experiments.e2_three_targets   # F3: 3 mục tiêu cùng góc               (~1 phút, 10 lõi)
python -m experiments.e3_resolution --axis range --theta 90   # F4: P_res theo Δw  (~1 giờ, 10 lõi)
python -m experiments.e3_resolution --axis angle --theta 90   # F5: P_res theo Δu  (~1 giờ, 10 lõi)
python -m experiments.e5_rmse_pair       # F6: RMSE cặp gần so với CRB           (~15 phút, 10 lõi)
python -m experiments.e6_complexity      # F7: thời gian theo N (tuần tự)        (~15 phút)
python -m experiments.e8_robustness      # F8: độ bền vững                       (~15 phút, 10 lõi)
```

Kết quả: `results/figs/*.png`, `results/*.csv`, `results/*.json`; cache Monte-Carlo ở `results/cache/`
(khoá theo hash cấu hình; xoá thư mục này nếu đổi code của hàm trial).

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
- `experiments/`: kịch bản thí nghiệm (mỗi file = một hình)
- `tests/`: pytest

## Tiến độ

Danh sách đầy đủ kèm tiêu chí nghiệm thu: [KE_HOACH_4_TUAN.md §5](KE_HOACH_4_TUAN.md). Làm lần lượt từ trên xuống.

- [x] 1. T0–T3: repo, geometry, signal, CRB
- [x] 2. Bổ sung geometry/signal (dạng sóng `orth`, `streams`, hook lệch mô hình)
- [x] 3. Bổ sung CRB (theo (u, w), SRL, chéo khối)
- [x] 4. `grids.py`
- [x] 5. `spectrum.py`
- [x] 6. `peaks.py`
- [x] 7. `mdl.py`
- [x] 8. `metrics.py`
- [x] 9. `mc.py`
- [x] 10. B0 MUSIC trường xa
- [x] 11. B1 2D-MUSIC và B1-r
- [x] 12. B2 Capon
- [x] 13. F1 sanity + tái tạo ca N=65
- [x] 14. Hiệu chỉnh SRL → dải quét
- [x] 15. Cổng quyết định baseline
- [x] 16. F2 bản nháp
- [x] 17. Bản thảo Chương 2
- [x] 18. B3 FFT-MUSIC
- [x] 19. `refine_dml` (hàm chi phí known-X + gradient + L-BFGS)
- [x] 20. AP-DML
- [x] 21. P1 = B3-init → AP-DML → joint DML
- [x] 22. Tiền xử lý Ĝ
- [x] 23. Cổng quyết định P1
- [x] 24. F2 đầy đủ
- [x] 25. F3
- [ ] 26. Bản thảo Chương 3 — *bạn tự viết báo cáo, agent không làm*
- [x] 27. Từ điển CS (u, w)
- [x] 28. SOMP + ℓ1-SVD
- [x] 29. M-SBL
- [x] 30. F4
- [x] 31. F5
- [x] 32. F6
- [x] 33. F7
- [x] 34. F8
- [x] 35. Code freeze
- [ ] 37. `run_all --quick`, `summary.csv`