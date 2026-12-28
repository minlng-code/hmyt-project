# Bài kiểm tra lần 3 — nhom14 — classification_the_risk_of_diabetic_retinopathy_using_oct_images

- Fork: https://github.com/minlng-code/hmyt-project 
- Thành viên (MSSV) và vai trò:
  - 202414858 — TV1, Nhánh A (FairVision-DR): huấn luyện GPU, FIS, ngưỡng, độ trễ
  - 202414864 — TV2, Nhánh B (OLIVES): dữ liệu, chia fold, baseline, biomarker
  - 202414861 — TV3, đánh giá và quản lý dữ liệu (Data Steward): CI, calibration, FAIR, TRIPOD+AI, repo
- Nguồn số liệu: báo cáo đồ án v3.1 (gọi tắt **BC**), bài báo IEEE (**BB**), slide v10.1, KT1, KT2. Ký hiệu "tính lại" là số suy ra bằng công thức từ bảng của BC, công thức ghi ngay tại chỗ.

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Q1.1 | X = OCT 3D 128×200×200 và SLO 200×200 của FairVision-DR (10.000 người); Y = DR đe dọa thị lực (VTDR: NPDR nặng hoặc PDR). Phụ: OLIVES, DR/DME và 5 biomarker | **Giữ.** Phân loại nhị phân có giám sát, đơn vị là người | KT2 C2; BC 3.2 |
| Metric chính + lý do FP/FN | KT1 Q1.2 | Độ nhạy tại độ đặc hiệu ≥ 80%, vì FN đắt hơn FP | **Lệch.** Lý do FN > FP giữ nguyên, nhưng KT2 và BC dùng AUC làm chính, ngưỡng Youden. Quy về metric KT1: OCT 3D (seed 0) đạt độ nhạy 90,4% ở độ đặc hiệu 89,4%, **thỏa** ràng buộc ≥ 80%. SLO MAE: seed 0–2 thỏa (Sp 80,0–80,9%, Se 67,8–68,6%), seed 3–4 không (71,4%; 72,6%); trung bình 77,1% nên **chưa thỏa** | KT2 B1; BC Bảng 4.10, 4.14; `results/so_sanh_nguong_youden_slo_mae.csv`; E1 |
| Gap KT1-1: hiệu năng giảm ngoài quần thể huấn luyện | KT1 Q2.2 | Ghi là còn mở, vì không có dữ liệu ngoài cùng nhãn VTDR | Còn mở, xem G1 | KT2 A3 |
| Gap KT1-2: chia theo mắt làm kết quả lạc quan | KT1 Q2.2 | Chia theo người | **Đã giải quyết** cho OLIVES: 5 fold theo bệnh nhân; chia theo mắt làm AUC cao thêm TB +0,9 [−1,0; +2,8] | BC 4.5; `src/Code/train_olives_resnet.py:93-104` |
| Gap KT1-3: công bằng và calibration ít được báo cáo | KT1 Q2.2 | Phân tích nhóm con và calibration | Trùng G3 và G5 | Xem G3, G5 |
| Gap KT1-4: nhãn mang thông tin nguồn dữ liệu | KT1 Q2.2 | Baseline không dùng ảnh | Trùng G4 | Xem G4 |
| G1: thiếu kiểm định ngoài | KT2 A3 | Chuyển encoder FairVision ↔ OLIVES; thử Kermany/Duke | **Chưa giải quyết.** Không có kết quả chuyển encoder hay kiểm định ngoài trong repo và báo cáo; đã ghi thành hạn chế | BC Bảng 5.1 |
| G2: dữ liệu nhỏ, thiếu CI | KT2 A3 | ≥ 3 seed, bootstrap CI theo BN | **Đã làm phần lớn:** 3–5 seed, bootstrap 2.000 lần, DeLong, Holm | BC 2.4, Bảng 4.2–4.13 |
| G3: công bằng ít được báo cáo | KT2 A3 | AUC từng nhóm, ES-AUC, PSD, thử FIS | **Đã làm, bằng chứng yếu:** FIS tăng ES-AUC +2,01 [−0,47; +3,76]; chỉ AUC nhóm Black có CI không chứa 0 (+1,81 [+0,62; +3,33]) | BC Bảng 4.5, 4.12, 4.13 |
| G4: nhãn gắn với nguồn dữ liệu | KT2 A3 | Baseline không dùng ảnh, tách lần khám đầu/cuối, chuyển trọng tâm sang biomarker | **Đã làm cho OLIVES:** ảnh hơn siêu dữ liệu 13,1–33,5 điểm AUROC ở 5 biomarker. **Chưa làm** baseline metadata cho FairVision | BC Bảng 4.7–4.9; `results/olives_biomarker_results.csv` |
| G5: thiếu calibration | KT2 A3 | Đường cong, in-the-large, slope, Brier kèm CI | **Một phần:** SLO có Brier, ECE, Hosmer–Lemeshow, Platt (ECE giảm 56–65%). Chưa có slope, in-the-large, CI cho Brier; chưa làm cho OCT 3D | BC Bảng 4.11 |
| Baseline | KT1 Q2.2 | r3d_18, ViT-B/16, ResNet-18; logistic BCVA + CST; ngưỡng đơn biến CST; logistic nhân khẩu cho FairVision | **Đã chạy trừ một:** r3d_18 94,98; ViT-B MAE 83,10; ResNet-18 OLIVES 90,55; logistic BCVA + CST 86,0; riêng CST 0,966 (lần đầu). **Chưa chạy:** logistic nhân khẩu FairVision | BC Bảng 4.2, 4.4, 4.7; 4.5 |
| Cách chia tập / leakage | KT1 Q4.2 | Chia theo người; fit chỉ trên train; assert không trùng ID | **Phần lớn đã làm.** FairVision: chia sẵn, một người một mẫu, **chưa có assert**. OLIVES: GroupKFold theo BN, có assert. Còn một điểm phải làm rõ: fold dùng để chọn epoch (A2) | `src/Code/train_olives_resnet.py:98,103-104` |
| PROBAST-1: ghi rõ quần thể, giới hạn | KT2 C3 | Datasheet, không suy rộng ra Việt Nam | **Một phần:** có datasheet rút gọn, nhưng mô tả quần thể FairVision còn sai (0.2, #3) | BC Bảng A.2 |
| PROBAST-2: kiểm tra học tắt FairVision | KT2 C3 | Mô hình chỉ dùng metadata, độ sáng | **Chưa làm** trong phạm vi báo cáo và repo | BC A.4 |
| PROBAST-3: xác nhận tiêu chí tuyển OLIVES | KT2 C3 | Đọc Summaries_DR_DME_Studies | **Đã làm:** PRIME loại mắt có CST > 320 µm; riêng CST tách hai thử nghiệm với AUC 0,966 (lần đầu), 0,722 (lần cuối) | BC 4.5 |
| PROBAST-4: calibration + Brier kèm CI | KT2 C3 | Hai nhánh | Một phần, như G5 | BC Bảng 4.11 |
| PROBAST-5: khóa cấu hình trước khi xem test | KT2 C3 | Ghi cấu hình nào chọn trên val | **Một phần:** epoch, ngưỡng, w hợp nhất, Platt đều chọn trên val; nhưng nhiều cấu hình vẫn được báo cáo trên cùng tập test, không có văn bản khóa trước | BC 2.5, 3.5 |
| PROBAST-6: bootstrap CI từng nhóm | KT2 C3 | Mọi nhóm | Đã có cho hiệu số giữa các mô hình; chưa có CI tuyệt đối cho AUC từng nhóm | BC Bảng 4.5, 4.13 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | **Đổi metric chính:** độ nhạy tại độ đặc hiệu ≥ 80% → AUC | KT1 Q1.2 | Để so được với FairVision (bài báo cáo AUC). KT2 không nêu thay đổi này; nay ghi lại và báo cáo cả hai ở E1 | KT2 B1; BC 2.4 |
| 2 | **Đính chính quần thể FairVision:** KT2 (C3, tính áp dụng) và BC 3.2 viết "người mắc đái tháo đường". Bài gốc không nói vậy | KT2 C3 | Bài gốc nêu mọi đối tượng đều phải có đo thị trường nên mẫu lệch về phía glôcôm (Section 3). Trong dữ liệu, **5.040/10.000 người có `dr_subtype = not.in.icd.table`**, tức không có mã DR, chứ không phải được xác nhận "có ĐTĐ, không DR" | arXiv:2310.02492 Section 3; quét đủ 10.000 file, `fairvision_scan.csv` [ĐIỀN: đưa file vào repo] |
| 3 | **Đính chính T0:** BC 3.2 viết mã ICD "ghi nhận tại cùng lần khám". Không có căn cứ; phát biểu của KT2 C2 ("bài không nêu") mới đúng | BC 3.2, Bảng A.3 mục 8a | Bài gốc chỉ nói nhãn lấy từ mã ICD trong hồ sơ, không nêu khoảng cách thời gian | arXiv:2310.02492, tr. 3 |
| 4 | **Đính chính checksum:** KT2 C1 ghi FairVision "có checksum" và nhóm "tự kiểm MD5" OLIVES. KT2 C1 và C4 | BC Bảng A.1 |
| 5 | **Đổi công thức SD:** chia n → chia n − 1. AUC 3D 94,98 ± 0,19 → ± 0,23; FIS 95,35 ± 0,17 → ± 0,21 | KT2 B1 | SD mẫu phù hợp hơn với 3–5 seed. **Còn sót:** ES-AUC (± 0,77; ± 0,56) và PSD (± 0,46; ± 0,22) trong BC trùng số KT2, tức có thể chưa đổi; nếu đúng, phải là ± 0,94; ± 0,69; ± 0,56; ± 0,27 (nhân √(3/2)) | Tính lại từ BC Bảng 4.4; [ĐIỀN: TV1 xác nhận từ results.json] |
| 6 | **SLO ViT-B MAE:** AUC 83,16 ± 0,36 → 83,10 ± 0,57; ES-AUC 74,10 ± 0,92 → 74,65 ± 1,70 | KT2 B1 | Trung bình cũng đổi nên không chỉ do công thức SD (0,36 đổi công thức chỉ thành 0,40); hai bộ lần chạy khác nhau. BC dùng `results_slo_aug_mae_e20_s012` và `_s34` | BC Bảng 4.2, Phụ lục C |
| 7 | **OCT 3D không pretrain:** 1 seed 93,51 → 3 seed 93,28 ± 0,21. Pretrain giải thích "khoảng một nửa" → **khoảng 62%** (1,70/2,76) chênh lệch với bài gốc | KT2 B2, B3 | Chạy thêm seed 1, 2 | BC Bảng 4.4 |
| 8 | **Thêm nhánh ViT-B ImageNet (augreg2) và phát hiện lỗi chuẩn hóa**; rút nhận định "ImageNet kém MAE khoảng 2,4 điểm" | Chưa có ở KT2 | Dùng mean/std ImageNet cho trọng số cần μ = σ = 0,5 (D5) | BC 4.2 |
| 9 | **Thêm hợp nhất muộn SLO + OCT 3D:** 94,98 → 95,33; với FIS 95,35 → 95,64 | Chưa có ở KT2 | Mỗi người có đủ hai ảnh, không cần huấn luyện lại | BC Bảng 4.6 |
| 10 | **Chuyển trọng tâm OLIVES sang 5 biomarker** | KT2 B5 | Nhãn DR/DME trùng tên thử nghiệm | BC 4.6 |
| 11 | **Sửa số đếm:** KT2 A2 ghi "9/12 bài từ 2021 trở đi", đúng là **10/12** (chỉ #5 và #12 là 2020) | KT2 A2 | Đếm sai | KT2 A2, cột 2 |
| 12 | **Sửa G2:** KT2 ghi #7 và #9 "chỉ đạt AUC 0,84–0,89". Theo chính ma trận KT2, #7 còn có 0,9070 (PDR/đã điều trị) | KT2 A3 | Bỏ sót một giá trị | KT2 A2 dòng 7 |
| 13 | **Bổ sung cho #9 (DME-RWKV):** AUC 0,8436 nằm ở Table 9, nhưng Figure 7b của bài ghi AUC trên **tập test là 0,7959** | KT2 A2 dòng 9 | Phát hiện khi kiểm ngẫu nhiên (B5) | doi:10.3390/bioengineering13010012 |
| 14 | **Sửa #10 (Lee 2021):** KT2 ghi "chỉ 1 hệ thống ngang người chấm". Tóm tắt bài: 2 hệ thống có độ nhạy cao hơn người chấm, 1 hệ thống tương đương | KT2 A2 dòng 10 | Đọc thiếu | doi:10.2337/dc20-1877 |
| 15 | **FairVision (#1) đã có bản tạp chí:** IEEE TPAMI 2026, tên bài và danh sách tác giả khác bản arXiv | KT2 A2 dòng 1 | Xuất bản 10/12/2026, sau KT2. Số liệu đang trích là của bản arXiv v3 | doi:10.1109/TPAMI.2026.3762017 |
| 16 | **KT2 A4 ghi "chính bài tự nêu nhãn ICD có thể nhiễu":** rà lại bản arXiv chưa thấy câu này; phần nói về nhãn nhiễu là về các dataset khác | KT2 A4, A2 dòng 1 | Có thể gán nhầm nhận định của nhóm cho bài. Đánh giá nguy cơ "Cao" ở miền Kết cục không đổi | arXiv:2310.02492 Section 3 |
| 17 | **Đường dẫn trong KT2 không tồn tại trên fork:** `src/train.py`, `src/data.py`, `src/models.py`, `src/utils.py`, `src/cache_fv_zip.py`, `src/olives_cv.py`, `results/fairvision/…`, `results/olives/…`. Mã và kết quả hiện nằm ở `src/Code/` và `results/*.csv` | KT2 B1–B4, C3 | KT2 dẫn đường dẫn dự kiến; mã nền chưa được đưa lên | `git ls-files` tại 9dbb335; `README.md`, mục "Known limitations" |
| 18 | **Ba script huấn luyện trong repo không khớp cấu hình đã báo cáo**, nên không phải mã sinh ra các bảng (chi tiết ở A1) | BC Bảng 3.4, 3.5 | Kết quả SLO sinh từ `train.py` của gói `oct_dr_pipeline_v7`, chưa có trong repo | `src/Code/commands.md`; `src/Code/README.md`, mục 2 |
| 19 | **SD của hợp nhất xếp chồng (baseline):** 0,27 → 0,25 | BB Bảng III | Tính lại từ từng seed | `results/fairvision_fusion_results.csv`; `src/Code/04_verify_results.py` |
| 20 | **Bổ sung cỡ mẫu #12 (Zang 2020):** 303 mắt / 250 người. KT2 ghi "tóm tắt không nêu n" | KT2 A2 dòng 12 | Đối chiếu bản toàn văn trên PMC, mục Materials | doi:10.1109/TBME.2020.3027231 |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A1["FairVision-DR<br/>10.000 người"] --> B1["Chia sẵn (cột use)<br/>6.000 / 1.000 / 3.000"]
  A2["OLIVES v2<br/>87 BN, 96 mắt"] --> B2["5 fold theo bệnh nhân<br/>9.408 B-scan"]
  B1 --> C1["Min-max từng ảnh/khối<br/>SLO 224², OCT 64×128×128"]
  B2 --> C2["Resize 224²<br/>chuẩn hóa hằng số"]
  C1 --> D1["ViT-B/16 SLO"]
  C1 --> D2["r3d_18 OCT 3D, có/không FIS"]
  C2 --> D3["ResNet-18<br/>DR/DME, 5 biomarker"]
  B2 --> D4["Baseline không ảnh<br/>logistic, MLP, HGB"]
  D1 --> E["Hợp nhất muộn<br/>w, stacking học trên val"]
  D2 --> E
  D1 --> F
  D2 --> F
  E --> F["Đánh giá: AUC, AP, Youden,<br/>ES-AUC, Brier/ECE, CI, DeLong"]
  D3 --> F
  D4 --> F
  F --> G["Phân tích lỗi, Grad-CAM"]
  G --> H["Bảng/hình trong báo cáo và bài báo"]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Tải và quét dữ liệu | [ĐIỀN: chưa có script trong repo] | `dataset.zip` (39,8 GB), `data_summary_dr.csv`; `OLIVES.zip` (33,9 GB), `OLIVES_Dataset_Labels.zip` | `fairvision_scan.csv`: 10.000 file, 0 lỗi. SHA-256: [ĐIỀN] | submit | 202414864 |
| 2. Tạo cache FairVision | `cache_fv.py` của gói `oct_dr_pipeline_v7` | `.npz` gốc | `slo_224/*.npy`, `3d_d64_s128/*.npy` trong Kaggle Dataset `fairvision-dr-cache`. SHA-256: [ĐIỀN] | — | 202414858 |
| 3. Vá mã, chụp môi trường | `src/Code/apply_patches.py`, `snapshot_env.py`, `cell1_prepare.py`, `cell2_patch_and_snapshot.py` | Mã nền v7 | `code_snapshot.zip` (mã, MD5, phiên bản thư viện): | submit | 202414858 |
| 4. Huấn luyện SLO, 6 cấu hình | `src/Code/run_slo.py`, `cell3_run.py`; lệnh đầy đủ ở `commands.md` | Cache `slo_224` | `results_slo_*.zip` (args.json, results.json, preds.npz, log) trên Drive | submit | 202414858 |
| 5. Huấn luyện OCT 3D, FIS | `src/Code/train_oct3d_fis.py`  | Cache `3d_d64_s128` | `results/fairvision_oct3d_auc_per_seed.csv`, `fairvision_fis_vs_baseline.csv` | submit | 202414858 |
| 6. OLIVES: ResNet-18, logistic, MLP, HGB | `src/Code/train_olives_resnet.py` (bản rút gọn); mã logistic, MLP, HGB: [ĐIỀN: chưa có] | OLIVES v2 | `results/olives_biomarker_results.csv`, `olives_drdme_metadata_baselines.csv` | submit | 202414864 |
| 7. Hợp nhất muộn | [ĐIỀN: chưa có trong repo] | preds.npz bước 4, 5 | `results/fairvision_fusion_results.csv` | submit | [ĐIỀN] |
| 8. Chỉ số, kiểm định, calibration (SLO) | `src/Code/01_metrics_per_seed.py`, `02_stats_tests.py`, `common.py`, `run_all.sh` | `results_slo_*.zip` | `metrics_per_seed.csv`, `calibration.csv`… trong `out/` | submit | 202414861 |
| 9. Hình, bảng, đối chiếu | `src/Code/03_figures.py`, `04_verify_results.py`, `results/build_comparison_tables.py` | `out/`, `results/*.csv` | Hình, `results/so_sanh_*.csv`, báo cáo, bài báo, slide | submit | 202414861 |


### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Min-max về [0, 1] | Từng ảnh/khối riêng, không học từ tập nào |
| Chuẩn hóa mean/std | Hằng số của trọng số pretrain, không fit | `src/Code/apply_patches.py:29-34` (SLO, `--norm_half`); `train_slo_vit.py:63-66` |
| Tăng cường | Chỉ khi train: `CachedFV(a.cache, "train", not a.no_aug, …)` | `src/Code/apply_patches.py:20-21`; `train_slo_vit.py:70-82` |
| Imputer | Không dùng. Ô trống biomarker (PAVF 6, FAVF 3) phải được che khỏi loss | 
| Chọn đặc trưng: 5/16 biomarker | Theo tần suất 31–67% trên **toàn bộ** 9.408 B-scan, không chỉ train. Chỉ nhìn tần suất nhãn, không nhìn hiệu năng; là hạn chế nhỏ | `train_olives_resnet.py:23`; BC Phụ lục B |
| SMOTE / oversampling / trọng số lớp | Không dùng (`--balance none`) | `src/Code/commands.md` |
| Scaler của hồi quy logistic OLIVES | 
| Trọng số nhóm của FIS | Bộ đệm 256 giá trị loss gần nhất, chỉ từ train | `train_oct3d_fis.py:69-80`, gọi ở dòng 164 |
| Chọn epoch, FairVision | AUC trên val | `train_slo_vit.py:184-188`; `train_oct3d_fis.py:170-174` |
| Chọn epoch, OLIVES | **Cần làm rõ:** script trong repo chọn epoch trên chính fold rồi báo cáo AUC cao nhất của fold đó, tức lạc quan | `train_olives_resnet.py:127-132`|
| Ngưỡng Youden | Val | `src/Code/01_metrics_per_seed.py:20` |
| Platt scaling | Val | `src/Code/02_stats_tests.py:83` |
| Trọng số w và stacking khi hợp nhất | Val, theo BC 3.4 |
| Xếp chồng ảnh + siêu dữ liệu (OLIVES) | Dự đoán ngoài fold; còn rò rỉ bậc hai nhẹ, thiên về lạc quan | BC Bảng 4.9, chú thích |

- **assert không trùng ID:** OLIVES có, tại `src/Code/train_olives_resnet.py:103-104`:

```python
overlap = set(train_df["Patient_ID"]).intersection(set(val_df["Patient_ID"]))
assert len(overlap) == 0, f"Patient leakage detected in fold {fold}: {overlap}"
```

  FairVision 

```python
ids = {s: set(df.loc[df["use"] == s, "filename"]) for s in ("training", "validation", "test")}
assert ids["training"].isdisjoint(ids["validation"])
assert ids["training"].isdisjoint(ids["test"])
assert ids["validation"].isdisjoint(ids["test"])
assert sum(map(len, ids.values())) == len(df) == 10_000
```

- **T0 và các biến có tại T0:** T0 = lúc chụp OCT/SLO. Có tại T0: ảnh OCT, SLO, tuổi, giới, chủng tộc, dân tộc; ở OLIVES thêm BCVA, CST, lần khám. **Không chắc có tại T0:** mã ICD dùng làm nhãn (0.2, #4); biến này chỉ là Y. Biomarker OLIVES do người chấm gán sau khi xem ảnh, nên là nhãn trong bài toán biomarker và chỉ là biến vào trong baseline DR/DME không dùng ảnh. Thuộc tính nhân khẩu không đưa vào mô hình.
- **Ngưỡng quyết định:** Youden trên val: `src/Code/01_metrics_per_seed.py:20`. Ngưỡng 0,108 (OCT 3D, seed 0), 0,030 (SLO ImageNet), 0,059 (SLO MAE).

### A3. Tái lập từ clone sạch

- **Lệnh tái lập** (theo `README.md`; tính lại số SLO từ dự đoán đã lưu, không huấn luyện lại):

```bash
pip install -r requirements.txt && cd src/Code && sh run_all.sh <thu_muc_chua_results_zip> out
python 04_verify_results.py
```

  Đã thử ngày 28/12/2026 trên clone sạch tại 9dbb335: `04_verify_results.py` chạy được, 20/20 dòng đối chiếu khớp.
- **Môi trường:** Kaggle GPU T4, PyTorch + AMP fp16, timm, torchvision; phân tích trên CPU (Python ≥ 3.9, numpy, scipy, scikit-learn, pandas, matplotlib). `requirements.txt` có đủ 6 mục
- **Seed:** 0–4 (SLO chính, OLIVES), 0–2 (OCT 3D, FIS, ablation).
- **Thời gian:** SLO 18,5–21 phút/seed; OCT 3D 95–105 phút/seed; biomarker khoảng 10 phút/seed.
- **Không trùng từng bit:** `cudnn.benchmark` bật; chạy lại MAE cùng seed lệch ≤ 0,04 điểm AUC (BC Bảng 4.3). Đây là mức sai lệch nhóm chấp nhận.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| AUC OCT 3D baseline, 3 seed | 94,98 ± 0,19 | 94,98 ± 0,23 | Trung bình không đổi; SD đổi công thức (0.2, #6) |
| AUC OCT 3D + FIS, 3 seed | 95,35 ± 0,17 | 95,35 ± 0,21 | Như trên |
| ES-AUC chủng tộc, baseline / FIS | 87,61 / 89,62 | 87,61 / 89,62 | Không đổi; SD cần kiểm (0.2, #6) |
| AUC SLO ViT-B MAE, 5 seed | 83,16 ± 0,36 | 83,10 ± 0,57 | Bộ lần chạy khác (0.2, #7) |
| AUC OCT 3D không pretrain | 93,51 (1 seed) | 93,28 ± 0,21 (3 seed) | Thêm 2 seed |
| AUC logistic BCVA + CST | 86,0 [80,8; 90,8] | 86,0 [80,8; 90,8] |  Không đổi |
| AUC ResNet-18 OLIVES, volume, 5 seed | 90,6 ± 0,9 | 90,55 ± 0,95 | Làm tròn và công thức SD |
| AUROC TB 5 biomarker, 5 seed | Chưa có | 0,897 ± 0,003 | Mới sau KT2. OOF seed 1 và 4 trùng nội dung, không khôi phục được, nên ensemble chỉ gồm 3 bộ |

## B. Review

### B1. Review tự động

- SHA được review: `9dbb33524f49856053108ceb353c72d70e52bcfc` · Ngày chạy: 28/12/2026 · chế độ offline. Chạy lại với `--online` 
- Lệnh:

```bash
S=submissions/classification_the_risk_of_diabetic_retinopathy_using_oct_images_nhom14
python scripts/validate_submission.py $S                          # [PASSED]
python scripts/review_project.py $S --milestone final
```

Tổng: ✅ 24 · ⚠️ 12 · ❌ 1 · 👤 6 · ➖ 6. Không có vấn đề nghiêm trọng.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 Cấu trúc bài nộp | 🟡 | S.MANIFEST: slug không có trong ngân hàng đề tài |
| M1 Phát biểu bài toán | 🟢 | |
| M1 Khảo sát y văn | 🟢 | |
| M1 EDA | 🟡 | M1.EDA |
| M1 Kỷ luật Git | 👤 | 2/4 commit đúng chuẩn; chưa khai báo `repo_link_optional` |
| M2 Zero-Leakage | 🟡 | M2.SPLIT_ASSERT |
| M2 Tiền xử lý | 🟢 | |
| M2 Baseline | 🟢 | |
| M2 Pull Request | 👤 | |
| M3 Mô hình | 👤 | |
| M3 Ablation | 🟢 | |
| M3 Huấn luyện | 🟡 | M3.REGULARIZATION |
| M3 Tracking | 🟡 | M3.TRACKING |
| M4 Đa độ đo, CI, calibration | 🟢 | |
| M4 XAI | 🔴 | M4.XAI |
| M4 Phân tích lỗi | 🟡 | M4.ERROR_ANALYSIS |
| FINAL Bài báo | 🟡 | F.PAPER_STRUCTURE, F.AI_DISCLOSURE, F.CREDIT |
| FINAL Tái lập | 🟡 | F.REQUIREMENTS, F.ABS_PATH |
| FINAL Slide | 🟢 | |
| FINAL Vấn đáp | 👤 | |

### B2. Xử lý phát hiện

| Mã check | Mức | file:dòng | Lỗi thật / dương tính giả | Hành động | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| M4.XAI | ❌ | BC 4.9 (tự ghi chưa có Grad-CAM) | **Lỗi thật** | Chạy Grad-CAM trên `best.pt`: ≥ 3 ca TP, ≥ 2 ca FP/FN. 
| M2.SPLIT_ASSERT | ⚠️ | `src/Code/train_olives_resnet.py:104` | **Dương tính giả cho OLIVES:** công cụ tìm mẫu câu assert có tên tập train/test, còn nhóm viết `assert len(overlap) == 0`. 
| M1.EDA | ⚠️ | Không có notebook EDA | **Lỗi thật:** thiếu phân bố nhãn, tương quan, nhân khẩu bằng mã | 
| M3.REGULARIZATION | ⚠️ | `src/Code/03_figures.py`; BC Hình 4.1 | **Dương tính giả một phần:** có weight decay, warmup, OneCycle, chọn epoch theo val; đường cong loss có trong báo cáo nhưng công cụ không đọc được hình .docx | Xuất hình ra `report/`. | 202414858 |
| M3.TRACKING | ⚠️ | `src/Code/01_metrics_per_seed.py:31` | **Lỗi thật:** chỉ có log và results.json, không có dashboard. Log của "ImageNet norm sai, có TC" đã mất | Giải trình; không chạy lại vì tốn GPU | 202414858 |
| M4.ERROR_ANALYSIS | ⚠️ | BC 4.9 | **Dương tính giả một phần:** có phân tích FP/FN bằng chữ và theo nhóm, chưa có theo từng ảnh | Thêm confusion matrix và ca sai cụ thể.| 202414861 |
| F.REQUIREMENTS | ⚠️ | `requirements.txt` | 6/6 gói cố định phiên bản |
| F.ABS_PATH | ⚠️ | `src/Code/apply_patches.py:11`; `cell1_prepare.py:5,11` | **Chấp nhận được:** các cell này chỉ chạy trên Kaggle; `apply_patches.py` nhận đường dẫn qua tham số | Giải trình | 202414858 |
| F.PAPER_STRUCTURE | ⚠️ | `report/et4248e_n14.pdf`; báo cáo .docx | **Dương tính giả:** có đủ Introduction và Conclusion, nhưng tiêu đề "I. INTRODUCTION" và "Chương 1. Giới thiệu đề tài" không được nhận từ PDF/.docx | Giải trình | 202414861 |

| Lỗi | Vị trí | Hành động |
|---|---|---|
| I.RESULT_TRACE báo ✅ (31/33 số khớp) nhưng các CSV trong `results/` được **chép tay từ báo cáo**, nên phép khớp là vòng tròn | `results/README.md` | Đưa results.json, preds.npz từng seed lên và sinh CSV bằng mã |
| M2.SPLIT_PATIENT báo ✅ dựa trên dòng không liên quan (`groups == g`, `num_groups`) | `src/Code/common.py:99` | Bằng chứng đúng là `train_olives_resnet.py:98` |
| Script huấn luyện không khớp báo cáo | A1 | Như A1 |



### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link | FairVision CC BY-NC-ND 4.0; OLIVES CC BY 4.0, v2, doi:10.5281/zenodo.7105232; đã ẩn danh từ nguồn. Ghi ngày tải, SHA-256 vào `data/CHECKSUMS.sha256` |
| Chia theo bệnh nhân + assert | Đạt cho OLIVES | `src/Code/train_olives_resnet.py:98,103-104` | Thêm assert ở A2 |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Chưa xác nhận | Mã logistic OLIVES chưa có trong repo; xem A2 | Đưa scaler vào `Pipeline`, chạy lại Bảng 4.7 nếu sai |
| Cố định random seed | Đạt | `train_slo_vit.py:24-28,135`; `train_oct3d_fis.py:23-27`; seed 0–4 và 0–2 (`commands.md`). Không trùng từng bit, lệch ≤ 0,04 điểm | — |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Chưa | `requirements.txt` 0/6 cố định; README có lệnh `run_all.sh` cho SLO | Cố định phiên bản, thêm lệnh cho OCT 3D và OLIVES |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Chưa (một phần) | Có AUC, AP, Se, Sp, PPV, NPV (BC Bảng 4.2, 4.10). F1 chưa có trong báo cáo; tính lại cho seed 0: OCT 3D ≈ 0,60, SLO ImageNet ≈ 0,34. Thiếu CI cho Se, Sp, AP | Tính từ preds.npz |
| XAI + phân tích lỗi | Chưa | Phân tích lỗi có ở BC 4.9; chưa có Grad-CAM | B2, dòng M4.XAI |
| Số liệu truy vết được tới output | Chưa (một phần) | `results/` có 24 CSV nhưng chép tay từ báo cáo; dự đoán gốc ở Drive | Đưa results.json, preds.npz lên |
| Trích dẫn có trong .bib, DOI đã xác minh | ĐẠT | `references.bib`: 36 mục. BC v3.1 có DOI cho hầu hết 42 tài liệu | 
| AI Disclosure + docs/ai_disclosure_log.md | Chưa | Có khai báo trong BC, thiếu file log; nội dung BC chưa đầy đủ (Phần F) | Tạo log, sửa khai báo trong BC và BB |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2:** so với bản KT1 đầu (Alzheimer), **bỏ cả 10 bài** OCT–Alzheimer vì đổi đề tài. KT1 viết lại lấy 10 bài cốt lõi từ 12 bài của KT2 A2; hai bài không tính vào 10 là OLIVES (bài hội nghị, không có hạng SJR) và Song 2025 (72 mắt, trộn nhiều bệnh).
- **Vị trí số liệu:** KT2 chưa ghi trang/bảng. KT1 viết lại (Q2.1c) đã ghi vị trí cho cả 10 bài; 3 bài mới chỉ đối chiếu ở tóm tắt (Tang 2021, Lam 2024, Liu X 2022).
- **Sau KT2**, báo cáo thêm Eye Fairness, FAS (TVST 2025), RED-Sphere, OcularBench, VLFAT, MIRAGE, vì các bài này dùng đúng hai dataset của nhóm.

| # bài | Số liệu trong ma trận | Vị trí trong bài gốc | Khớp? |
|---|---|---|---|
| 2 (OLIVES) | bAcc OCT 70,15 ± 4,69 | arXiv:2209.11195, Table 2, tr. 7 | Khớp |
| 9 (DME-RWKV) | AUC 0,8436 | Table 9, dòng "Ours": 84,36 (75,09–92,62) | Khớp số, **nhưng** Figure 7b ghi AUC test 0,7959; bài không giải thích chênh lệch. Khi so sánh nên trích cả hai |
| 10 (Lee 2021) | Độ nhạy 50,98–85,90% | Mục kết quả "performance", Figure 1A | Khớp; phần diễn giải của KT2 sai (0.2, #15) |

- **Cách chọn ngẫu nhiên:** `random.seed(14); sorted(random.sample(range(1, 13), 3))` → `[2, 9, 10]` (Python 3); ở mỗi bài lấy số đầu tiên trong cột "Kết quả chính". Lần kiểm này làm trên bản trực tuyến (arXiv, PMC); [ĐIỀN: thành viên mở PDF gốc xác nhận trang, ghi MSSV].
- **Kết quả kiểm DOI (`--online`):
- **So sánh với y văn bằng kết quả cuối:**

| So với | Nhóm | Bài gốc | Vì sao không hoàn toàn công bằng |
|---|---|---|---|
| FairVision, OCT 3D | 94,98 ± 0,23 | 92,22 ± 0,53 | Nhóm pretrain Kinetics (bài không pretrain), khối thu nhỏ 64×128×128, 5 epoch (bài 50). Mã gốc (commit f16fa27) **chọn epoch theo AUC test**, nhóm chọn theo val. Không kết luận "vượt bài gốc" |
| FairVision, OCT 3D + FIS | 95,35 ± 0,21; ES-AUC 89,62 | 93,37; ES-AUC 85,78 | FIS là cách cài đặt của nhóm; c = 0,5 chưa quét |
| FairVision, SLO ViT-B | 83,10 ± 0,57 (MAE); 82,61 ± 1,30 (ImageNet) | 85,22 ± 0,21 | **Thấp hơn 2,1–2,6 điểm**, chưa rõ nguyên nhân. Nhóm 20 epoch (bài 50); riêng MAE chạy 50 epoch ở seed 0 không cải thiện (83,25) |
| OLIVES, DR/DME | bAcc 82,8 ± 1,7 (volume, pretrain); 67,7 (không pretrain, 1 seed) | 70,15 ± 4,69 | Bài đo mức B-scan, chia theo mắt, không pretrain. So đúng điều kiện nhất là 67,7, nằm trong ± 1 SD |
| OLIVES, 5 biomarker | AUROC 0,897 ± 0,003 | 0,676–0,819 (Kokilepersaud 2023) | Bài chia theo mắt, test 20 mắt |

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Độ lệch của việc chưa xong tính đến 28/12/2026. Ngày xong lấy theo ngày commit.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Baseline 3D 3 seed + FIS 3 seed | 202414858 | M3 | 08/11 | 08/11 (theo KT2) | `results/fairvision_fis_vs_baseline.csv` | 0 |
| Trích 9.408 B-scan, 5 fold theo BN | 202414864 | M3 | 08/11 | 08/11 (theo KT2) | BC 3.2; file manifest chưa có trong repo | 0 |
| ResNet-18 OLIVES 5 seed + logistic | 202414864 | M3 | 08/11 | 08/11 (theo KT2) | `results/olives_drdme_metadata_baselines.csv` | 0 |
| AUC fp16 so với fp32 | 202414858 | M3 | 15/11 | BC 4.8: lệch 1,7·10⁻⁵, đạt tiêu chí < 0,005; 28–33 ms so với 119–138 ms/BN |
| Seed 3, 4 cho baseline và FIS | 202414858 | M4 | 22/11 | **Chưa** | BC Bảng 4.4 vẫn 3 seed | +36. GPU dồn cho nhánh SLO sau khi phát hiện lỗi chuẩn hóa 
| Ablation tiền xử lý OCT 3D | 202414858 | M4 | 22/11| BC 3.3: phân vị, chuẩn hóa Kinetics, độ sâu 128 chưa thử | +36. Còn 1,06 điểm chưa giải thích |
| Chuyển encoder FairVision → OLIVES | 202414858 | M4 | 29/11 |
| Kiểm tra học tắt Nhánh A | 202414858 | Final | 06/12 | 
| Đọc Summaries_DR_DME_Studies | 202414864 | M3 | 15/11 | BC 4.5: PRIME loại CST > 320 µm | 
| Phát hiện 5 biomarker | 202414864 | M4 | 22/11 | BC Bảng 4.8, 4.9: AUROC kèm CI. Thiếu F1
| MLP/logistic, tách lần đầu/cuối | 202414864 | M4 | 22/11 | BC Bảng 4.7 |
| Áp mô hình biomarker lên FairVision | 202414864 | M4 | 29/11 | **Chưa** | Không có trong BC | +29. FairVision không có nhãn biomarker để chấm |
| Kiểm định ngoài hoặc ghi hạn chế | 202414864 | Final | 06/12 | Chọn phương án ghi hạn chế | BC Bảng 5.1 |
| Bootstrap CI theo BN, Nhánh A | 202414861 | M3 | 15/11 | một phần | BC Bảng 4.2, 4.5, 4.13. 
| Calibration + Brier kèm CI, hai nhánh | 202414861 | M3 | 15/11 | **Một phần** | BC Bảng 4.11: chỉ SLO, thiếu slope, in-the-large, CI 
| Logistic Nhánh A (tuổi, giới, chủng tộc) | 202414861 | M4 | 22/11 | BC A.4 | +36. Chỉ cần `data_summary_dr.csv`, làm được trước Final |
| Checksum, MD5, datasheet | 202414861 | M4 | 29/11 | **Một phần** | Datasheet rút gọn BC Bảng A.2; chưa có checksum | +29 |
| TRIPOD+AI; cỡ mẫu theo Riley | 202414861 | Final | 13/12 | TRIPOD | BC Bảng A.3: 52 mục con = 26 Có, 17 Một phần, 8 Chưa, 1 không áp dụng | +15 cho Riley |
| Commit code và output lên fork | Chung | M3 | 09/11 | 05/12, một phần | Commit đầu 508387e (05/12), b361e08 (08/12), 9dbb335 (10/12). Mã nền huấn luyện vẫn chưa có | +26; phần còn thiếu +49 |
| Báo cáo cuối, slide, demo, PR cuối | Chung | Final | 20/12 | Báo cáo v3.1, slide v10.1, bài báo: có |
| *Phát sinh:* sửa chuẩn hóa SLO, chạy lại ImageNet 5 seed × 2 | 202414858 | — | — | BC 4.2 | Không có trong kế hoạch |
| *Phát sinh:* hợp nhất muộn SLO + OCT 3D | | BC 4.4 | Không có trong kế hoạch |
| *Phát sinh:* OCT 3D không pretrain, thêm seed 1, 2 | 202414858 | — | — | BC Bảng 4.4 | Không có trong kế hoạch |

**Nhận xét:** các việc trễ rõ nhất đều thuộc loại "củng cố bằng chứng" (thêm seed, calibration slope, checksum, logistic). Thời gian của chúng bị việc phát sinh chiếm.

### C2. Kỷ luật Git

Số liệu tại 9dbb335, ngày 28/12/2026.

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1-proposal | Chưa | — |
| gd2-dataset-eda | Chưa | — |
| gd3-preprocessing | Chưa | — |
| gd4-baseline-model | Chưa | — |
| gd5-proposed-model | Chưa (KT2 ghi là có) | — |
| gd6-evaluation-xai | Chưa | — |
| gd7-ieee-paper | Chưa | — |
| `submit/classification_the_risk_of_diabetic_retinopathy_using_oct_images-nhom14` | Có | `9dbb33524f49856053108ceb353c72d70e52bcfc` |

- Issue báo cáo tuần: [ĐIỀN] / 15 tuần
- Commit đúng quy ước: **2/6 (33%)** trên toàn nhánh nộp; công cụ của lớp đếm 2/4 vì chỉ tính commit chạm thư mục hiện tại. Lệnh đếm (19b9324 là commit gốc của lớp trước khi nhóm commit):

```bash
git log --no-merges --format=%s 19b9324..HEAD | wc -l
git log --no-merges --format=%s 19b9324..HEAD | grep -cE '^(feat|fix|docs|style|refactor|perf|test|chore|build|ci|data|exp|revert)(\([^)]+\))?!?: .+'
```


### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Project Lead & ML Architect | 202414858 | r3d_18, ViT-B, FIS, ablation, độ trễ | `src/Code/run_slo.py`, `commands.md`; BC 4.2–4.3, 4.8 |
| Data & Preprocess Specialist | 202414864 | Quét 10.000 file FairVision, OLIVES 5 fold theo BN, biomarker, baseline siêu dữ liệu | `src/Code/train_olives_resnet.py`; BC 4.5–4.6 |
| Evaluation & XAI Specialist | 202414861 | CI, DeLong, Holm, calibration, công bằng | BC 4.7; `src/Code/01_metrics_per_seed.py`, `02_stats_tests.py`. 
| Documentation & MLOps Engineer | 202414861 chủ trì; cả ba cùng viết | Báo cáo, bài báo, slide, FAIR/TRIPOD | BC Phụ lục A |


### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Nhãn DR/DME trùng tên thử nghiệm | **Xảy ra đúng như lo ngại:** PRIME loại CST > 320 µm; ảnh (97,6) không hơn BCVA + CST (98,6) ở lần đầu | Chuyển trọng tâm sang 5 biomarker, thêm baseline siêu dữ liệu | BC 4.5, 4.6 |
| Tiêu chí "bAcc trong ± 1 SD của bài" không còn phù hợp | Bản không pretrain (67,7) nằm trong ± 1 SD của 70,15; bản pretrain thì không | Báo cáo cả hai, tách lần khám | BC Bảng 4.7 |
| Chia theo BN thay vì theo mắt có được chấp nhận | Lợi thế giả của chia theo mắt nhỏ: +0,9 [−1,0; +2,8] | Giữ chia theo BN | BC 4.5; |
| FIS là diễn giải của nhóm | Vẫn đúng; c chưa quét | Ghi rõ "nhóm tự cài đặt", công bố công thức | BC Hình 3.6; BB công thức (3)–(5) |
| Bằng chứng FIS yếu | **Vẫn yếu:** 3 seed; ở ngưỡng cố định, chênh lệch độ đặc hiệu Black–White còn rộng thêm (từ −6…−8 lên −9…−10 điểm) | Chỉ kết luận "xu hướng" | BC 4.3 |
| Output nằm ở Kaggle/Drive | **Đã gây mất dữ liệu:** OOF biomarker seed 1, 4 trùng nội dung, không khôi phục được; mất log một cấu hình SLO | Ensemble dùng 3 bộ còn lại, ghi rõ; chép số tổng hợp vào `results/` | BC Bảng 4.9, 5.1 |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| Sau 13/10/2026, [ĐIỀN: ngày] | Đổi đề tài từ Alzheimer sang DR | (a) giữ Dryad 28 người; (b) đổi sang bệnh có dữ liệu OCT công khai lớn | 28 người không đủ để huấn luyện hay kiểm định | KT1 bản 13/10, Q3.2; 0.2 #1 |
| Trước 09/11/2026 | Chia OLIVES 5 fold theo bệnh nhân | (a) theo mắt như bài gốc; (b) theo bệnh nhân | 9 BN có hai mắt, 8/9 bị tách nếu chia theo mắt | KT2 B2, C3 |
| Trước 09/11/2026 | r3d_18 pretrain Kinetics, khối 64×128×128, 5 epoch | (a) đúng cấu hình bài: 128×200×200, batch 2, 50 epoch; (b) thu nhỏ + pretrain | Vừa một GPU T4 và hạn mức tuần. Đánh đổi: không còn tái lập đúng bài gốc | KT2 B3; BC Bảng 3.5 |
| [ĐIỀN: ngày] | Chuẩn hóa μ = σ = 0,5 cho augreg2, rút nhận định cũ | (a) giữ kết quả cũ; (b) chạy lại 5 seed × 2 mức tăng cường | Thẻ trọng số yêu cầu 0,5; cả 6/6 cặp đều tăng | BC Bảng 4.3 |
| [ĐIỀN: ngày] | Hợp nhất muộn thay vì huấn luyện chung hai nhánh | (a) hợp nhất đặc trưng; (b) hợp nhất logit | Không cần huấn luyện lại, ghép cặp được theo seed. Lợi ích nhỏ: +0,23 đến +0,34 | BC 4.4 |

- **Rủi ro còn lại đến Final:** (1) mã nền huấn luyện chưa có trong repo, còn script đang có thì khác báo cáo; (2) phiên bản thư viện chưa cố định; (3) họ tên đang công khai trên fork; (4) chưa có Grad-CAM; (5) báo cáo và bài báo còn các câu cần đính chính (0.2 #3, #4).

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Có kế hoạch 15 tuần, bảng FAIR ở KT2; **DMP viết lần đầu ở D2** | KT2 C1; D2 | DMP có sau khi đã huấn luyện, đúng loại lỗi thượng nguồn sách cảnh báo |
| 2. Thu thập | Không thu thập mới; tải FairVision-DR và OLIVES v2 (Zenodo) | BC 3.2 | Không ghi ngày tải. Bản FairVision trên Drive từng thiếu: Test chỉ 911/3.000 file, Training chỉ có ảnh .jpg; phải dùng bản gốc `dataset.zip` |
| 3. Xử lý và làm sạch | Quét đủ 10.000 file: 0 lỗi, cùng 9 khóa, cùng kích thước; ghép nhãn OLIVES 9.408 dòng | `fairvision_scan.csv`, `manifest_olives_firstlast.csv` (chưa có trong repo) | 8 khối OCT bị QC đánh dấu nghiêng/ra ngoài khung vẫn giữ nguyên, chưa đo ảnh hưởng (slide 17) |
| 4. Chuẩn hóa | Quy về uint8, kích thước cố định; nhãn nhị phân từ `dr_subtype`, trùng cột `dr` chính thức (909 ca) | `src/Code/commands.md` (`--label_key dr_subtype`) | Không dùng DICOM/FHIR; hai dataset khác định nghĩa nhãn (ICD so với tên thử nghiệm) |
| 5. Phân tích và tái lập | Lưu args, results, preds từng lần chạy; AUC tính lại từ preds.npz trùng results.json (SLO) | BC 3.1 R1, Chương 4 | Chưa có phiên bản thư viện; mất OOF 2 seed |
| 6. FAIR và chia sẻ | Chỉ chia sẻ mã, manifest và kết quả tổng hợp; không chia sẻ ảnh, cache | `git ls-files`: không có ảnh, cache, checkpoint | Mã chưa có DOI/Release |
| 7. Lưu trữ và hủy an toàn | Dữ liệu ở Google Drive và Kaggle Dataset (Private) | KT2 B5, C1 | Trước KT3 chưa có thời hạn và quy trình xóa; quy định ở D2.4 |
| Lớp ngang: quản trị | Phân công theo nhánh A/B | KT2 B4 | Không có nhật ký thay đổi dữ liệu |
| Lớp ngang: bảo mật, riêng tư | Dữ liệu ẩn danh từ nguồn; dùng MSSV | BC Phụ lục A.1 | `data/link_tai_du_lieu.txt` để công khai link thư mục Drive của nhóm. Phải rà xem thư mục đó có ảnh hoặc cache FairVision không (CC BY-NC-ND): [ĐIỀN: kết quả rà] |
| Lớp ngang: pháp lý, đạo đức | CC BY-NC-ND 4.0 và CC BY 4.0; IRB của đơn vị phát hành | BC 2.5 | Chưa lưu bản chụp trang giấy phép kèm ngày |
| Lớp ngang: Data Steward | 202414861 | KT2 phần thành viên | Chưa có kiểm tra định kỳ trước KT3 |

### D2. DMP rút gọn (≤ 2 trang)

**1. Loại dữ liệu**

| Loại | Dữ liệu | Định dạng | Dung lượng | Số mẫu |
|---|---|---|---|---|
| Thô | FairVision-DR `dataset.zip` + `data_summary_dr.csv` | .npz (OCT 128×200×200 và SLO 200×200, uint8), .csv | 39,8 GB | 10.000 người |
| Thô | OLIVES v2: `OLIVES.zip`, `OLIVES_Dataset_Labels.zip` | Ảnh B-scan 504×496, ảnh đáy mắt, bảng nhãn | 33,9 GB; 6,3 MB | 87 BN, 96 mắt, 78.185 B-scan, 1.268 ảnh đáy mắt |
| Dẫn xuất | Cache `slo_224`, `3d_d64_s128`, `olives_bscan224.npy` | .npy | ≈ 0,5; 10,5; 0,5 GB | 10.000; 10.000; 9.408 |
| Dẫn xuất | Trọng số `best.pt` | PyTorch | ≈ 133 MB/lần chạy (r3d_18) | Mỗi cấu hình × seed |
| Dẫn xuất | args.json, results.json, preds.npz, `oof_preds*.csv` | JSON, NPZ, CSV | Mỗi lần chạy |

**2. Công cụ, phần mềm, mã nguồn.** Mở `.npz/.npy` bằng NumPy. Huấn luyện: PyTorch, torchvision (r3d_18), timm (ViT-B). Trọng số pretrain được coi là một phần của dữ liệu và phải ghi cả **chuẩn hóa đi kèm**: `vit_base_patch16_224.mae`; `vit_base_patch16_224.augreg2_in21k_ft_in1k` (μ = σ = 0,5); Kinetics-400. Mã đối chiếu: FairVision commit f16fa27. Phiên bản: [ĐIỀN từ `requirements.txt`].

**3. Chuẩn dữ liệu.**
- Nhãn FairVision có gốc là **mã ICD**, nhưng bản phát hành chỉ còn tên nhóm (`severe.npdr`, `pdr`…), không có mã gốc hay phiên bản ICD, nên không ánh xạ ngược được.
- DICOM, HL7 FHIR, LOINC, SNOMED CT: Không áp dụng — cả hai bộ phát hành dạng .npz, ảnh và .csv. **Hệ quả:** mất thẻ thiết bị, khoảng cách điểm ảnh và thời điểm chụp; không kiểm được khác máy, không quy đổi pixel sang µm, muốn nối với PACS bệnh viện phải tự viết bước chuyển.
- Quy ước nội bộ: mã seed, tên cấu hình trong tên file; biến theo từ điển D3.

**4. Bảo tồn, kho lưu trữ, thời hạn.**

| Phần | Nơi lưu | Phiên bản / định danh | Chia sẻ công khai |
|---|---|---|---|
| Dữ liệu thô | Drive nhóm; nguồn gốc là bản chính | OLIVES: DOI 10.5281/zenodo.7105232 (v2). FairVision: không có DOI cho dữ liệu, ghi ngày tải + SHA-256 | Không, dẫn link nguồn |
| Cache ảnh | Kaggle Dataset (Private), Drive | SHA-256 trong `data/CHECKSUMS.sha256` | **Không:** CC BY-NC-ND cấm phân phối bản phái sinh |
| Trọng số | Drive | Tên cấu hình + seed + SHA-256 | Không, đến khi làm rõ trọng số có bị coi là bản phái sinh |
| Mã, manifest, kết quả tổng hợp | Fork GitHub | Commit SHA; Release khi nộp Final | Có. `preds.npz` chỉ gồm điểm số và nhãn; bỏ cột nhân khẩu trước khi công khai |

Sau học phần: không bộ nào cần DUA hay cấp quyền riêng. Nhóm giữ mã và kết quả trên GitHub; giữ dữ liệu thô và cache **6 tháng** sau bảo vệ để trả lời phản biện, rồi 202414861 xóa trên Drive (cả thùng rác), Kaggle và máy cá nhân, ghi biên bản vào issue. [ĐIỀN: nhóm xác nhận thời hạn]

**5. Truy cập, tái sử dụng, quyền riêng tư.**
- Căn cứ dùng: FairVision CC BY-NC-ND 4.0 (phi thương mại, không phát hành bản sửa đổi); OLIVES CC BY 4.0 (ghi nguồn).
- Khử định danh: do đơn vị phát hành thực hiện, có IRB. Nhóm không nối hai bộ với nguồn nào khác.
- Rủi ro tái định danh đặc thù:
  - *Tổ hợp nhân khẩu hiếm:* CSV của FairVision có tuổi ghi đến phần thập phân cùng giới, chủng tộc, dân tộc, ngôn ngữ, hôn nhân; ở test chỉ có 113 người Hispanic, 15 người có VTDR.
  - *Sinh trắc học:* mạch máu võng mạc trên ảnh SLO và ảnh đáy mắt có tính nhận dạng cá nhân.
  - *Tên thư mục OLIVES:* chứa mã bệnh nhân, mắt, tuần khám, tên thử nghiệm (ẩn danh nhưng nối được theo thời gian).
  - *Chữ in, metadata ảnh:* [ĐIỀN: kết quả kiểm mẫu ảnh OLIVES có chữ in hoặc thẻ TIFF chứa ngày không]. EXIF/GPS, thẻ DICOM: không áp dụng, vì không có ảnh tự chụp và không có DICOM.
- Biện pháp đã áp dụng: không đưa ảnh vào repo; chỉ báo cáo số tổng hợp theo nhóm; cache để Private; ảnh minh họa trong báo cáo không kèm nhân khẩu.
- Biện pháp bổ sung: thư mục Drive chỉ chia sẻ theo tài khoản thành viên, tắt "bất kỳ ai có liên kết"; không dán dòng dữ liệu cá nhân vào công cụ AI.

**6. Giám sát thực hiện.** Data Steward: 202414861; dự phòng: 202414864. Trước mỗi mốc nộp, chạy checklist: (a) `sha256sum -c data/CHECKSUMS.sha256`; (b) `validate_submission.py`; (c) repo không có `.npz/.npy/.pt`; (d) quyền chia sẻ Drive; (e) preds.npz đủ số seed và **không trùng hash giữa các seed** (chặn lỗi OOF seed 1 và 4). Bằng chứng: [ĐIỀN: link issue lần kiểm đầu tiên].

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm |
|---|---|
| Protocol (làm gì, vì sao) | KT2 C2 (câu hỏi, kết cục, T0) và BC 1.3 (RQ1–RQ3, giả thuyết). Chưa đăng ký trước |
| DMP (dữ liệu quản lý thế nào) | Mục D2 của file này; `dmp.json` |
| CRF / bảng biến (mỗi mẫu có giá trị nào) | Nhóm không tự thu thập. Vai trò CRF do `data_summary_dr.csv` (FairVision, 1 dòng/người) và `manifest_olives_firstlast.csv` (OLIVES, 1 dòng/B-scan) đảm nhiệm |

**FairVision-DR.** Quét 10.000 file `.npz`: đủ 9 khóa ở mọi file. Tỷ lệ thiếu bên trong từng cột CSV: [ĐIỀN: chạy `thu_thap_bang_chung.sh`, mục D3].

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| `filename` | Mã mẫu, một người một file | chuỗi | — | 10.000 giá trị duy nhất | Có | CSV | 0 |
| `use` | Tập chia sẵn | phân loại | — | training 6.000; validation 1.000; test 3.000 | Không phải biến lâm sàng | CSV | 0 |
| `oct_bscans` | Khối OCT | uint8 | mức xám | 128×200×200; giá trị 0–255 | Có, **đầu vào X** | .npz | 0 |
| `slo_fundus` | Ảnh SLO | uint8 | mức xám | 200×200 | Có, **đầu vào X** | .npz | 0 |
| `dr_subtype` | Mức DR theo ICD | phân loại | — | no.dr.diagnosis, not.in.icd.table, mild.npdr, moderate.npdr, severe.npdr, pdr | **Không rõ** (thời điểm ghi mã không nêu) | .npz | 0; nhưng 50,4% là `not.in.icd.table` |
| `dr` | Nhãn hai lớp chính thức, **Y** | nhị phân | — | vision threatening (909) / non-vision threatening (9.091) | Không rõ, như trên | CSV | 0 |
| `dr_class` | Nhãn 3 mức, **không dùng** (severe NPDR nằm ở lớp 1 cùng NPDR nhẹ) | số nguyên | — | 0: 7.611; 1: 1.629; 2: 760 | Không rõ | .npz | 0 |
| `race` | Chủng tộc tự khai; dùng cho công bằng và FIS | phân loại | — | Asian, Black, White (test: 233/452/2.315) | Có | CSV, .npz |
| `gender` / `male` | Giới | phân loại | — | female, male (test: 1.665/1.335) | Có | CSV / .npz | 
| `ethnicity` / `hispanic` | Dân tộc | phân loại | — | non-hispanic, hispanic (test: 2.887/113) | Có | CSV / .npz |
| `age` | Tuổi, chưa dùng trong mô hình | số thực | năm | [ĐIỀN: min–max] | Có | CSV (không có trong .npz) |
| `language`, `maritalstatus` | Ngôn ngữ, hôn nhân; không dùng | phân loại | — | Theo ReadMe của bộ dữ liệu | Có | CSV, .npz |

**OLIVES.** Tên cột chép theo file nhãn gốc: [ĐIỀN: đối chiếu lại chữ hoa/thường với `OLIVES_Dataset_Labels`].

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| Patient ID | Mã BN, **khóa chia fold** | số nguyên | — | 87 giá trị | Có | File nhãn | 0 |
| Eye ID | Mã mắt | số nguyên | — | 96 giá trị; 9 BN có hai mắt | Có | File nhãn | 0 |
| Thử nghiệm | PRIME hoặc TREX-DME; đồng thời là **Y** của bài DR/DME | nhị phân | — | DR = PRIME (40 mắt), DME = TREX (56 mắt) | Có | Thư mục | 0 |
| Lần khám | Mốc khám | thứ bậc | tuần / số thứ tự | PRIME W0–W104; TREX V1–V27; dùng lần đầu và cuối | Có | Thư mục | 0 |
| Vị trí lát | Thứ tự B-scan trong khối | số nguyên | — | 49 lát/khối | Có | Tên file | 0 |
| BCVA | Thị lực tốt nhất sau chỉnh kính | số nguyên | chữ cái ETDRS  | 0–100 | Có | File nhãn | 
| CST | Độ dày vùng trung tâm | số | µm (bài gốc không ghi đơn vị, nhóm suy từ độ lớn) | Trung vị lần đầu 272 (PRIME), 478 (TREX) | Có | File nhãn | 
| IRHRF | Điểm tăng phản xạ trong võng mạc, **Y** | nhị phân | — | 0/1; dương 67,4% | Người chấm gán sau khi chụp | File nhãn | 0 |
| FAVF | Dịch kính còn dính hoàn toàn, **Y** | nhị phân | — | 0/1; 55,5% | Như trên | File nhãn | 0,03 (3/9.408) |
| IRF | Dịch trong võng mạc, **Y** | nhị phân | — | 0/1; 43,5% | Như trên | File nhãn | 0 |
| DRT/ME | Dày võng mạc / phù hoàng điểm, **Y** | nhị phân | — | 0/1; 31,9% | Như trên | File nhãn | 0 |
| PAVF | Dịch kính dính một phần, **Y** | nhị phân | — | 0/1; 31,7% | Như trên | File nhãn | 0,06 (6/9.408) |
| 11 biomarker còn lại | Chỉ dùng trong baseline logistic/MLP 16 biomarker | nhị phân | — | 0/1; tần suất ở BC Hình B.1 | Như trên | File nhãn | preretinal 0,02; vitreous debris 0,09; còn lại 0 |

### D4. Truy vết nguồn gốc

- **Sơ đồ luồng số lượng (n bệnh nhân / n mẫu):**

```mermaid
flowchart TD
  F0["FairVision30k: 30.000 người"] --> F1["Thư mục DR: 10.000 người / 10.000 mẫu"]
  F1 --> F2["Quét file: loại 0"]
  F2 --> T["Train 6.000<br/>565 dương (9,4%)"]
  F2 --> V["Val 1.000<br/>83 dương (8,3%)"]
  F2 --> S["Test 3.000<br/>261 dương (8,7%)"]
  O0["OLIVES: 87 BN / 96 mắt / 78.185 B-scan"] --> O1["Chỉ giữ lần khám đầu và cuối có nhãn biomarker"]
  O1 --> O2["87 BN / 192 volume / 9.408 B-scan<br/>= 96 × 49 × 2"]
  O2 --> O3["5 fold theo BN<br/>17–18 BN, 36–40 volume mỗi fold"]
```

Phân rã nhãn FairVision (đếm trên đủ 10.000 file):

| `dr_subtype` | Train | Val | Test | Tổng | Nhãn Y |
|---|---|---|---|---|---|
| no.dr.diagnosis | 1.508 | 265 | 798 | 2.571 | 0 |
| not.in.icd.table | 3.021 | 504 | 1.515 | 5.040 | 0 |
| mild.npdr | 583 | 103 | 270 | 956 | 0 |
| moderate.npdr | 323 | 45 | 156 | 524 | 0 |
| severe.npdr | 93 | 11 | 45 | 149 | 1 |
| pdr | 472 | 72 | 216 | 760 | 1 |
| **Tổng (dương)** | **6.000 (565)** | **1.000 (83)** | **3.000 (261)** | **10.000 (909)** | |

- **Khớp với KT1, KT2?** KT2 B1 và C4 (n = 3.000, ≈ 261 ca dương, 192 volume, 87 BN, 96 mắt): **khớp**. KT1 viết lại (Q3.1): **khớp**. Bản KT1 đầu dùng Dryad và OCT-C8 nên không so được, xem 0.2 #1.
- **Phiên bản + checksum (so với KT2 C1):** OLIVES không đổi: v2, MD5 công bố `e08f4198aa919d6900bd30525c137933` và `e0b14b14f457e4abcafafdd60b8d3952`; nhóm tự kiểm: [ĐIỀN: khớp/không, ngày]. FairVision: SHA-256 `dataset.zip`, `data_summary_dr.csv`.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Gộp 6 mức `dr_subtype` thành 2 lớp | 10.000; 909 dương | `commands.md` (`--label_key dr_subtype`); mã ánh xạ: | Trùng cột `dr` chính thức |
| Coi `not.in.icd.table` là âm tính | 5.040 (55,4% số ca âm) | Như trên | Theo định nghĩa bộ dữ liệu; là nguồn nhiễu nhãn lớn nhất |
| Không loại khối OCT nghiêng/lệch khung | 8 khối bị đánh dấu, loại 0 | Slide 17; [ĐIỀN: script QC] | Giữ đúng tập test để so với bài gốc |
| OLIVES: chỉ dùng lần khám đầu và cuối | 78.185 → 9.408 B-scan | Chỉ hai lần này có nhãn biomarker |
| Chỉ mô hình hóa 5/16 biomarker | Bỏ 11 nhãn | `src/Code/train_olives_resnet.py:23` | Mất cân bằng; vitreous debris (30,1%) đủ tần suất nhưng bài gốc không dùng |
| Che ô trống khỏi loss | PAVF 6, FAVF 3 | Không điền khuyết nhãn |
| Loại hai tệp OOF biomarker seed 1, 4 | 2/5 bộ dự đoán  | Nội dung trùng nhau |

### D5. Lỗi thượng nguồn

- **Lỗi:** ảnh SLO đưa vào ViT-B augreg2 được chuẩn hóa bằng mean/std ImageNet, trong khi trọng số này cần μ = σ = 0,5. Khoảng đầu vào thành [−2,12; +2,25] thay vì [−1; +1], rộng gấp khoảng 2,2 lần.
- **Phát hiện ở đâu, khi nào:** ở bước phân tích kết quả, [ĐIỀN: ngày; sau KT2], khi đối chiếu lại cấu hình đã chạy với thẻ trọng số. Trong lúc sửa, nhóm còn phát hiện hai lần chạy bị thiếu cờ `--norm_half` (BC 3.5). Bản vá: `src/Code/apply_patches.py:25-44`.
- **Gốc ở giai đoạn:** 3 (xử lý), do giai đoạn 1 không yêu cầu ghi thông số đi kèm trọng số pretrain.
- **Chi phí sửa:**
  - GPU: 10 lần chạy lại (5 seed × có/không tăng cường), 18,5–21 phút mỗi lần, tức **≈ 3,1–3,5 giờ GPU** (tính lại từ BC Bảng 3.5). 
  - Kết quả bị đổi: AUC ImageNet 80,93 → 82,61 (có tăng cường), 80,89 → 82,91 (không); hiệu ghép cặp +1,94 [−0,77; +4,65], p = 0,09, n = 3.
  - Kết luận bị đổi: rút câu "ImageNet kém MAE khoảng 2,4 điểm"; sau sửa, hiệu chỉ −0,49 [−1,92; +0,94], p = 0,40.
- **Mục DMP lẽ ra đã chặn:** D2.2, dòng "trọng số pretrain phải ghi cả chuẩn hóa đi kèm". Kiểm tra tự động tương ứng: so mean/std của pipeline với `timm.data.resolve_data_config(model)` và dừng nếu khác.
- **Lỗi thượng nguồn thứ hai, chưa sửa được:** nhãn DR/DME của OLIVES chính là tên thử nghiệm và PRIME loại mắt CST > 320 µm. Gốc ở giai đoạn 2 (thu thập, do bên phát hành). Không sửa được bằng mã; nhóm chỉ đổi bài toán sang biomarker.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

Câu hỏi KT1: OCT/SLO có đủ nhạy để làm bước sàng lọc VTDR trước bác sĩ nhãn khoa, với độ đặc hiệu ≥ 80%, không?

| Câu hỏi | Gap | Phương pháp | Kết quả (metric chính KT1; 95% CI) | Hạn chế |
|---|---|---|---|---|
| Từ OCT 3D, phát hiện VTDR với độ nhạy cao ở độ đặc hiệu ≥ 80%? | G2, G5 | r3d_18 pretrain Kinetics; ngưỡng Youden trên val | Seed 0: **độ nhạy 90,4% [86,2; 93,4] ở độ đặc hiệu 89,4% [88,2; 90,5]** (Wilson, tính lại từ 236/261 và 2.449/2.739). AUC 3 seed 94,98; CI theo seed [94,40; 95,56] (t, n = 3) | 1 seed cho metric KT1; ngưỡng Youden, chưa chọn theo quy tắc ≥ 80%; PPV chỉ ≈ 45% ở tỷ lệ bệnh 8,7% |
| Từ SLO 2D? | G1 | ViT-B/16 MAE, ImageNet | MAE: Se 71,0%, Sp 77,1%; ImageNet: Se 75,0%, Sp 75,6% (TB 5 seed): trung bình **chưa đạt ràng buộc ≥ 80%**; ba seed MAE đạt thì Se chỉ ≈ 68%. AUC 83,10 [82,39; 83,81] | Thấp hơn bài gốc ≈ 2 điểm; chưa kiểm tra học tắt |
| Hiệu năng có đều giữa các nhóm? | G3 | FIS; AUC từng nhóm, DeLong | FIS: ES-AUC +2,01 [−0,47; +3,76]; AUC Black +1,81 [+0,62; +3,33] nhưng vẫn thấp hơn White ≈ 5 điểm (91,0 so với 96,3) | Asian 16, Black 59 ca dương; không cải thiện ở ngưỡng cố định |
| Hợp nhất SLO + OCT có thêm giá trị? | — | Stacking trên val | 94,98 → 95,33; 95,35 → 95,64; cả 6/6 lần tăng | Nhỏ; không cải thiện công bằng |
| Ảnh có thêm thông tin ngoài siêu dữ liệu? | G4 | OLIVES, 5 fold theo BN, HGB cùng fold | 5 biomarker: +13,1 [+9,8; +16,9] đến +33,5 [+24,8; +41,9] điểm AUROC. DR/DME: không hơn BCVA + CST | 87 BN, một phòng khám |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không?** **Trả lời một phần, ở mức kiểm định nội bộ.**
  - OCT 3D: có, trên 3.000 người cùng nguồn, seed 0 đạt ràng buộc với độ nhạy 90,4%.
  - SLO một mình: chưa đủ.
  - Chưa kết luận được cho sàng lọc thực tế: nhãn là mã ICD chứ không phải bác sĩ chấm, mẫu không phải quần thể sàng lọc đái tháo đường, chưa có kiểm định ngoài. Càng chưa cho Việt Nam.
  - Bản KT1 đầu hỏi về Alzheimer; dự án không có kết quả nào trả lời câu hỏi đó.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | A: không rõ; B: cao | **A: cao (tăng)**; B: cao | Nay biết FairVision yêu cầu có đo thị trường, mẫu lệch về glôcôm, và 50,4% không có mã DR nào | 0.2 #3; bảng D4 |
| Biến dự báo | Thấp – không rõ | **Không rõ (không đổi)** | Đã sửa lỗi chuẩn hóa SLO. Nhưng chưa kiểm tra học tắt cho FairVision và không biết thiết bị chụp | D5; 0.1 PROBAST-2 |
| Kết cục | Cao | **Cao (không đổi)** | A: nhãn ICD, không rõ thời điểm. B: xác nhận nhãn DR/DME là tiêu chí tuyển chọn; bài toán biomarker có nguy cơ thấp hơn vì nhãn do người chấm gán | 0.2 #4; BC 4.5 |
| Phân tích | Cao | **Cao, đã giảm một phần** | Đã có: 3–5 seed, bootstrap, DeLong, Holm, Brier/ECE, baseline siêu dữ liệu. Còn thiếu: slope, in-the-large, logistic Nhánh A, cỡ mẫu Riley; nhiều cấu hình cùng xem một tập test; cách chọn epoch của OLIVES chưa rõ (A2) | BC 4.2–4.7, A.4 |

Miền đầu **tăng** so với KT2 không phải vì dự án kém đi, mà vì nhóm biết rõ hơn về dữ liệu.

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | **Nhãn và quần thể FairVision không đúng với câu hỏi sàng lọc DR**, và không có kiểm định ngoài | 5.040/9.091 ca âm là "không có trong bảng ICD"; mẫu lệch về glôcôm; không có tập ngoài nào | AUC 95 đo khả năng tách "có mã VTDR" khỏi phần còn lại của một phòng khám mắt, có thể lạc quan so với sàng lọc thật | Không sửa được dữ liệu. Sửa được cách viết và thêm phân tích độ nhạy: bỏ `not.in.icd.table` khỏi test rồi tính lại AUC từ preds.npz |
| 2 | **Bằng chứng công bằng dựa trên nhóm quá nhỏ** | Sai số lấy mẫu của AUC (Hanley–McNeil, tính lại): Asian 16 ca dương, SLO MAE 80,4 ± 6,7 điểm; Black 59 ca, OCT 3D 89,2 ± 2,8 điểm. Mọi CI tổng hợp của FIS chứa 0 | Không được nói "FIS làm mô hình công bằng hơn"; chỉ nói "xu hướng cùng chiều ở 3 seed" | Một phần: thêm seed 3, 4 giảm nhiễu huấn luyện, không giảm nhiễu do ít ca dương |
| 3 | **Chưa tái lập được từ repo** | Mã nền sinh ra kết quả chưa có; ba script huấn luyện khác cấu hình báo cáo (A1); `results/` chép tay; phiên bản thư viện, checksum chưa có; mất OOF 2 seed và 1 log | Người ngoài chưa kiểm chứng được số liệu, dù số có thể đúng | **Có**, phần lớn: đưa mã v7, results.json, preds.npz lên và cố định phiên bản. Không cần huấn luyện lại |

## F. Khai báo dùng AI

**Mã nguồn của đồ án** (tiền xử lý, huấn luyện, đánh giá, thống kê trong `src/Code/` và gói `oct_dr_pipeline_v7`): theo khai báo của nhóm ngày 28/12/2026, do thành viên **tự viết**, khớp với khai báo trong báo cáo v3.1.

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|

| Claude | Báo cáo, slide: đối chiếu tài liệu tham khảo, dựng một số bảng và hình, sửa văn bản | Theo khai báo cuối báo cáo v3.1 |
