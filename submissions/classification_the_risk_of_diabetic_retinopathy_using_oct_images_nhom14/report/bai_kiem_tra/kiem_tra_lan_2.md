# Bài kiểm tra lần 2 — nhom14 — [CLASSIFICATION THE RISK OF DIABETIC RETINOPATHY USING OCT IMAGES]

> **Bản hợp nhất, lập ngày 28/12/2026.** Gộp hai tài liệu cùng mang tên "kiểm tra lần 2": (1) bài kiểm tra lần 2, phần A–D, số liệu tháng 11/2026; (2) biên bản chạy công cụ kiểm tra ngày 08/12/2026, nay là phần E.
> Nội dung phần A–D giữ nguyên, kể cả các chỗ sai đã phát hiện sau này; đính chính nằm ở `kiem_tra_lan_3.md`, mục 0.2. Chỉ sửa ba lỗi trình bày: điền URL fork, điền ô trạng thái bị thiếu ở dòng "Đọc toàn văn" (B4), bỏ một ký tự `/` thừa (D).

- Fork: https://github.com/minlng-code/hmyt-project · Nhánh: gd5-proposed-model
- Đề tài: Phân loại nguy cơ bệnh võng mạc đái tháo đường (DR) bằng ảnh OCT — hai nhánh: (A) Harvard-FairVision DR, (B) OLIVES
- Thành viên (MSSV) và vai trò:
  - 202414858 — TV1, Nhánh A (FairVision-DR): huấn luyện GPU, FIS, ngưỡng, latency. Phụ trách trong file: B1, B2, B3 phần FairVision; A4
  - 202414864 — TV2, Nhánh B (OLIVES): dữ liệu, chia fold, baseline, biomarker. Phụ trách trong file: B1, B2, B3 phần OLIVES; A3; B5
  - 202414861 — TV3, Đánh giá và quản lý dữ liệu: CI, calibration, mốc logistic, FAIR, TRIPOD+AI, repo. Phụ trách trong file: A1, C1–C4, B4, D
  - Mỗi người đọc toàn văn 4 bài trong A2 (phân công ở cuối A2) và phải trả lời được con số chính của cả hai nhánh.

## A. Literature Review và research gaps

### A1. Chiến lược tìm kiếm

Số kết quả PubMed là số tra lại ngày 09/11/2026 bằng đúng truy vấn ghi trong bảng (PubMed, bộ lọc năm xuất bản). Cột "Số bài giữ lại" ghi ID trong `DR_Literature_Review.xlsx`, xếp theo truy vấn tương ứng với chủ đề của bài.

| Nguồn (PubMed, Scopus, IEEE Xplore, Google Scholar…) | Từ khóa / truy vấn | Khoảng năm | Số kết quả | Số bài giữ lại |
|---|---|---|---|---|
| PubMed — Q1. Dịch tễ DR | `(diabetic retinopathy) AND (prevalence) AND (systematic review OR meta-analysis)` | 2020–2026 | 323 | 1 (#1) |
| PubMed — Q2. AI phát hiện DME trên OCT | `(diabetic macular edema) AND (OCT) AND (deep learning OR artificial intelligence)` | 2020–2026 | 269 | 4 (#2, #6, #7, #8) |
| PubMed — Q3. Dự báo đáp ứng anti-VEGF | `(diabetic macular edema) AND (anti-VEGF) AND (OCT) AND (deep learning OR predict*)` | 2020–2026 | 131 | 5 (#9, #10, #12, #13, #14) |
| PubMed — Q4. AI trên OCTA cho DR | `(diabetic retinopathy) AND (OCTA OR OCT angiography) AND (deep learning OR machine learning)` | 2020–2026 | 112 | 10 (#3, #4, #15–#22) |
| PubMed — Q5. Sàng lọc DR bằng ảnh đáy mắt, kiểm định thực tế | `(diabetic retinopathy) AND (fundus photograph*) AND (deep learning) AND (validation OR screening)` | 2020–2026 | 183 | 6 (#5, #24–#28) |
| PubMed — Q6. Mô hình nền tảng võng mạc | `(foundation model) AND (retinal OR retina) AND (self-supervised)` | 2020–2026 | 33 | 1 (#29) |
| PubMed — Q7. Dataset/benchmark OCT, OCTA công khai | `(retinal OCT OR OCTA) AND (public dataset OR benchmark) AND (diabetic OR macular edema)` | 2014–2026 (mở rộng để lấy bài gốc của dataset) | 78 | 9 (#30, #31, #34–#40) |
| arXiv, Google Scholar (theo tên dataset); trích dẫn ngược từ các bài trên | `FairVision`, `Harvard-FairVision30k`, `OLIVES dataset`; danh mục tham khảo của #2, #3, #4 | Không giới hạn | Không áp dụng — tìm theo tên hoặc trích dẫn, không có số kết quả | 4 (#11, #23, #32, #33) |
| **Tổng** | | | **1.129 lượt** ở 7 truy vấn PubMed (chưa loại trùng giữa các truy vấn) | **40 bài**: 35 bài 2020–2026, 5 bài 2014–2019 |

Đặc điểm 40 bài giữ lại: 34 bài Q1, 3 bài Q2, 2 bài hội nghị (NeurIPS D&B, ICAART), 1 preprint (arXiv); 5 bài tổng quan hoặc phân tích gộp (#1–#5), 11 bài gốc của dataset/benchmark (#30–#40), 24 bài phát triển hoặc kiểm định mô hình và so sánh phương pháp (#6–#29).

Tiêu chí chọn / loại bài:
- Chọn: (1) AI/ML trên OCT hoặc OCTA cho DR/DME: phát hiện, phân độ, dự báo đáp ứng điều trị; (2) bài dùng ảnh đáy mắt nhưng nhãn lấy từ OCT (#7, #8), hoặc là bằng chứng về kiểm định ngoài, triển khai thực tế (#24–#28), vì dùng cho khoảng trống G1, G2; (3) tổng quan, phân tích gộp và dịch tễ làm bối cảnh; (4) bài gốc của dataset công khai mà nhóm dùng hoặc có thể dùng; (5) ưu tiên tạp chí Q1/Q2, xuất bản 2020–2026.
- Loại: bài không có kết quả định lượng; bài chỉ có ảnh đáy mắt mà không có nhãn OCT, không kiểm định ngoài hay triển khai thực tế; bài không phải DR/DME (ví dụ chỉ AMD, glôcôm), trừ bài gốc của dataset; bài không có DOI hay link truy được; bản trùng (giữ bản đầy đủ mới nhất).
- Ngoại lệ có ghi lý do: 5 bài trước 2020 (#34, #35, #38, #39, #40) giữ lại vì là bài gốc của dataset công khai; preprint FairVision (#33) và bài NeurIPS OLIVES (#32) vì là nguồn của chính hai dataset nhóm dùng; bài hội nghị ICAART (#11) vì là một trong số ít bài dùng Siamese cho dự báo đáp ứng anti-VEGF.
- Điểm yếu tự nhận: (1) lúc dựng ma trận nhóm không lưu lịch sử tìm kiếm, nên số kết quả trên là số **tra lại** hôm 09/11/2026; số bài loại ở từng bước sàng lọc (tiêu đề, tóm tắt, toàn văn) không còn và không được báo cáo; (2) cách xếp bài vào từng truy vấn là theo chủ đề, một số bài có thể đã được tìm qua trích dẫn chứ không nằm trong kết quả truy vấn

### A2. Ma trận y văn (≥ 10 bài, ưu tiên 3–5 năm gần nhất)

Số # trong ngoặc là ID trong `DR_Literature_Review.xlsx`. 9/12 bài từ 2021 trở đi.

| # | Bài (tác giả, năm) | DOI / link | Dataset (n, nguồn) | Phương pháp | Kết quả chính (metric, giá trị) | Kiểm định ngoài? (có / không) | Hạn chế chính |
|---|---|---|---|---|---|---|---|
| 1 (#33) | Luo Y et al., 2024 (FairVision, arXiv v3) | https://doi.org/10.48550/arXiv.2310.02492 | Harvard-FairVision30k: 30.000 BN (10.000 DR), 1 OCT 3D + 1 SLO/BN; chia sẵn 6.000/1.000/3.000 | 3D ResNet (OCT), ViT-B (SLO); Fair Identity Scaling (FIS) | VTDR, OCT 3D: AUC 92,22 ± 0,53 → 93,37 với FIS; SLO ViT-B: 85,22 → 85,71; ES-AUC chủng tộc (3D) 81,97 → 85,78 | Không | Nhãn từ mã ICD (có thể nhiễu); một hệ thống y tế Hoa Kỳ; không mô tả tiền xử lý; không báo cáo calibration |
| 2 (#32) | Prabhushankar M et al., 2022 (OLIVES, NeurIPS D&B) | https://doi.org/10.48550/arXiv.2209.11195 | 96 mắt, thử nghiệm PRIME (DR) và TREX-DME (DME), 1 phòng khám Texas; 9.408 B-scan có nhãn 16 biomarker | ResNet-18 DR vs DME; huấn luyện đa phương thức; contrastive theo nhãn lâm sàng | bAcc DR vs DME: OCT 70,15 ± 4,69; OCT + biomarker 82,33 ± 3,59; AUROC TB 5 biomarker 0,790 (contrastive theo CST) | Không | 1 phòng khám, 96 mắt; bệnh nhân thử nghiệm, không phải quần thể sàng lọc; phụ lục (tỷ lệ chia, siêu tham số) không có trong PDF |
| 3 (#6) | Tang F et al., 2021 | https://doi.org/10.2337/dc20-3064 | 100.727 ảnh OCT, 4.261 mắt, 2.329 người; 3 hãng máy; 7 tập ngoài | CNN đa nhiệm (ResNet-34 3D cho Cirrus, ResNet 2D cho B-scan) | DME: AUROC 0,937–0,965 (tập chính), 0,906–0,956 (tập ngoài) | Có | Chỉ ảnh đạt chất lượng; hồi cứu; hiệu năng giảm ở một số tập ngoài |
| 4 (#2) | Lam C et al., 2024 (tổng quan + phân tích gộp) | https://doi.org/10.2337/dc23-0993 | 53 nghiên cứu (28 OCT, 25 ảnh đáy mắt) | Phân tích gộp AUROC, độ nhạy, độ đặc hiệu | OCT: AUROC gộp 0,985, nhạy 95,9%, đặc hiệu 97,9%; chỉ 13/53 nghiên cứu có kiểm định ngoài | Không áp dụng — tổng quan | Định nghĩa DME không chuẩn hóa; nghi thiên lệch xuất bản; thiếu dữ liệu nhân khẩu |
| 5 (#15) | Le D et al., 2020 | https://doi.org/10.1167/tvst.9.2.35 | 131 mắt OCTA (UIC) + 46 mắt ngoài (Đài Loan) | VGG16 transfer learning, 3 lớp (chứng / ĐTĐ chưa DR / DR) | ACC 87,3% (CV 5-fold) → 70,8% ở tập ngoài | Có | Mẫu nhỏ, 1 máy; dùng cả hai mắt một người |
| 6 (#19) | Ryu G et al., 2021 | https://doi.org/10.1038/s41598-021-02479-6 | OCTA nhiều kích thước quét; chuẩn tham chiếu UWF-FA | CNN | AUC 0,919–0,976; nhạy 86–97%, đặc hiệu 94–99% | Có | Ít trung tâm; FA chỉ có ở một phần bệnh nhân |
| 7 (#20) | Li Y et al., 2023 | https://doi.org/10.3390/diagnostics13172770 | EviRed (Pháp): train 875 mắt / 444 BN, test 97 mắt / 53 BN | Hợp nhất lai OCTA 6×6 và 15×15 mm | AUC: có DR 0,8868; PDR/đã điều trị 0,9070 | Không | Tập test nhỏ (3 mắt PDR); nhãn từ ảnh đáy mắt |
| 8 (#10) | Song T et al., 2025 | https://doi.org/10.3389/fmed.2025.1505530 | 72 mắt / 72 BN phù hoàng điểm (DME, RVO, CNV), 1 bệnh viện Bắc Kinh; chia 8:2 | ResNet-50 cải tiến dự báo đáp ứng anti-VEGF | AUC 0,9928 (ngày 1), 0,9998 (tháng 1), 0,9996 (tháng 3) | Không | Rất nhỏ, 1 trung tâm, trộn nhiều bệnh; không nêu số ảnh mỗi tập |
| 9 (#14) | Liu Y et al., 2026 (DME-RWKV) | https://doi.org/10.3390/bioengineering13010012 | 402 mắt / 371 BN DME, 1 trung tâm Thượng Hải; 5-fold CV | Vision-RWKV đa phương thức (OCT + UWF + lâm sàng) | Đáp ứng anti-VEGF: AUC 0,8436; ACC 80,44% | Không | 1 trung tâm; tác giả tự nêu cần kiểm định ngoài |
| 10 (#28) | Lee AY et al., 2021 | https://doi.org/10.2337/dc20-1877 | ~311.600 ảnh, ~23.700 cựu chiến binh, 2 cơ sở VA (Seattle, Atlanta) | So sánh đối đầu 7 hệ thống AI sàng lọc DR thương mại | Nhạy 50,98–85,90%, đặc hiệu 60,42–83,69%; chỉ 1 hệ thống ngang người chấm | Có (dữ liệu thực tế độc lập) | Ảnh đáy mắt, không phải OCT; quần thể chủ yếu nam |
| 11 (#8) | Liu X et al., 2022 | https://doi.org/10.1016/j.oret.2021.12.021 | 3.060 mắt / 1.582 BN (Úc, Ấn Độ, Thái Lan) + 698 mắt / 537 BN (Anh); nhãn CI-DME từ OCT | Học sâu dự đoán DME (chuẩn OCT) từ ảnh đáy mắt màu | Đặc hiệu 80%, nhạy 81% (chuyên gia 59%/70%) | Có | Ảnh 2D không thay OCT khi cần định lượng; chưa tiến cứu |
| 12 (#17) | Zang P et al., 2020 (DcardNet) | https://doi.org/10.1109/TBME.2020.3027231 | OCT/OCTA của nhóm OHSU (tóm tắt không nêu n); CV 10-fold | CNN dense, phân độ DR 2/3/5 mức | ACC 95,7% (2 lớp), 85,0% (3 lớp), 71,0% (5 mức) | Không | 1 trung tâm; tóm tắt không nêu cỡ mẫu |

Phân công đọc toàn văn (mỗi người 4 bài, theo phần mình phụ trách):
- TV1 (202414858): #1 FairVision, #3 Tang, #6 Ryu, #12 Zang
- TV2 (202414864): #2 OLIVES, #7 Li, #8 Song, #9 Liu 2026
- TV3 (202414861): #4 Lam, #5 Le, #10 Lee, #11 Liu 2022

### A3. Research gaps

| Mã | Khoảng trống (1–2 câu) | Bằng chứng (số # trong A2) | Dự án của nhóm giải quyết bằng cách nào |
|---|---|---|---|
| G1 | Mô hình OCT/OCTA hiếm khi được kiểm định ngoài, và hiệu năng giảm khi đổi quần thể hoặc thiết bị. | #4: chỉ 13/53 nghiên cứu kiểm định ngoài; #5: ACC 87,3% → 70,8%; #3: AUROC tập ngoài thấp hơn tập chính; #10: hiệu năng dao động lớn ngoài thực tế | Một phần: chuyển encoder FairVision ↔ OLIVES (khác máy, khác quần thể) có đối chứng from-scratch và ImageNet (tuần 12); thử Kermany/Duke ở tuần 13, nếu không làm được thì ghi rõ thành hạn chế. Nhóm **không** có dữ liệu ngoài cho đúng bài toán VTDR. |
| G2 | Dữ liệu nhỏ, một trung tâm cho kết quả gần tuyệt đối và không có khoảng tin cậy. | #8: AUC ≈ 0,99 trên 72 mắt; trong khi #7 (875 mắt) và #9 (402 mắt) chỉ đạt AUC 0,84–0,89 | Dùng FairVision (10.000 BN, test 3.000); chia theo bệnh nhân; báo cáo trung bình ± SD qua ≥ 3 seed và bootstrap CI theo bệnh nhân; với OLIVES (87 BN) nêu rõ CI rộng (~±5 điểm AUC). |
| G3 | Công bằng giữa các nhóm nhân khẩu hầu như không được báo cáo. | #1 là bài duy nhất trong A2 (và 1/40 trong ma trận) báo cáo AUC theo chủng tộc, giới, dân tộc; #10 cho thấy hiệu năng đổi theo địa điểm | Báo cáo AUC từng nhóm, ES-AUC, PSD; tái lập và thử FIS (B1, B2); bootstrap CI cho nhóm nhỏ (Asian 233 BN test). |
| G4 | Nhãn tham chiếu thường không độc lập hoặc gắn với cách thu thập, nên AUC có thể đo "nguồn dữ liệu" hơn là bệnh. | #1: nhãn VTDR lấy từ mã ICD; #2: nhãn DR/DME chính là tên thử nghiệm. Kết quả của nhóm: chỉ BCVA + CST đã đạt AUC 0,986 ở lần khám đầu của OLIVES (B1) | Thêm baseline không dùng ảnh (hồi quy logistic trên BCVA, CST, biomarker, thống kê độ sáng); báo cáo riêng lần khám đầu và cuối; đề xuất chuyển trọng tâm OLIVES sang phát hiện biomarker. |
| G5 | Các bài chỉ báo cáo phân biệt (AUC, ACC); calibration và Brier hầu như vắng mặt. | Cột kết quả của cả 12 bài trong A2 (lấy từ tóm tắt) không có calibration hay Brier; cần xác nhận khi đọc toàn văn | Bổ sung đường cong calibration, calibration-in-the-large, slope, Brier kèm CI (tuần 10–13). **Hiện nhóm cũng chưa làm** (C4). |

### A4. Thẩm định 1 bài quan trọng nhất trong A2 bằng PROBAST+AI

Bài số #1 (Luo et al., FairVision) · Lý do chọn: là nguồn của dataset chính (Nhánh A), của baseline nhóm tái lập (AUC 92,22) và của phương pháp FIS mà nhóm đề xuất ở Mốc 3. Thẩm định phần *đánh giá mô hình* (performance evaluation) vì nhóm dùng lại kết quả này làm mốc.

| Miền | Nguy cơ sai lệch (thấp / cao / không rõ) | Căn cứ (trích dẫn hoặc số trang trong bài) |
|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao (tính áp dụng); không rõ (nguy cơ sai lệch) | Toàn bộ 30.000 BN từ một hệ thống y tế (Harvard Ophthalmology AI Lab, Hoa Kỳ), hồi cứu, mỗi BN một lần chụp; phần đã đọc không nêu tiêu chí chọn/loại, khoảng thời gian, thiết bị chụp. Nhân khẩu: White 78,6%, Black 13,7%, Asian 7,7%. [CẦN ĐIỀN số trang: mục mô tả dataset trong `Havard_Fair_Vision.pdf`] |
| Biến dự báo | Không rõ | Đầu vào là OCT 3D 128×200×200 và SLO 200×200, định nghĩa rõ; nhưng bài không nêu thiết bị, quy trình chụp và tiền xử lý, nên không biết biến có được thu thập giống nhau ở mọi BN và mù với kết cục không. |
| Kết cục | Cao | VTDR (severe NPDR hoặc PDR) lấy từ mã ICD trong hồ sơ, không phải người chấm độc lập theo thang chuẩn; chính bài tự nêu nhãn ICD có thể nhiễu. Mã ICD do bác sĩ ghi sau khi xem ảnh (có thể gồm cả OCT này), nên có nguy cơ nhãn không độc lập với biến dự báo; thời điểm ghi mã so với lần chụp không được nêu. |
| Phân tích | Cao | Chia cố định 6.000/1.000/3.000, một mẫu mỗi BN (không rò rỉ theo BN — điểm tốt). Nhưng: chỉ báo cáo AUC và chỉ số công bằng, không có calibration, Brier; độ bất định chỉ là SD qua seed, không có CI theo BN; nhóm thiểu số nhỏ (Asian test ≈ 233) mà không có CI; không kiểm định ngoài. Chi tiết FIS (cách ước lượng OT, thang trọng số) không đủ để tái lập (B3). |

Tính áp dụng cho bài toán của nhóm: dùng được làm mốc tái lập trên cùng dataset. Không dùng được để kết luận cho bệnh nhân Việt Nam (khác quần thể, khác máy, nhãn ICD) hay cho bối cảnh sàng lọc thực tế.

## B. Kết quả và timeline

### B1. Kết quả hiện có

Nhánh A: tập test cố định của FairVision-DR, n = 3.000 BN (dương 8,7%). Nhánh B: OLIVES, 5 fold theo bệnh nhân (87 BN, 96 mắt, 192 volume lần khám đầu + cuối). TB ± SD là qua seed (SD chia cho n).

| Mô hình | Tập đánh giá (cách chia, n) | Metric chính (giá trị, 95% CI nếu có) | Metric phụ | Nguồn số liệu (file / notebook / W&B) |
|---|---|---|---|---|
| Baseline 1 (Mốc 2) — A: r3d_18 Kinetics-400, OCT 3D 64×128×128, 5 epoch | Test FairVision, chia sẵn, n = 3.000; 3 seed (0, 1, 2) | AUC 94,98 ± 0,19. Chưa có CI theo BN cho AUC tổng (đang làm tuần 10) | ES-AUC chủng tộc 87,61 ± 0,77; Mean PSD 3,54 ± 0,46; AUC Black 89,2 ± 0,6. Seed 0, ngưỡng Youden 0,108 chọn trên val: nhạy 90,4%, đặc hiệu 89,4%, bAcc 89,9% | `results/fairvision/r3d_e5/seed{0,1,2}/results.json`; `results/fairvision/compare_fis_vs_baseline.csv`; lệnh trong `src/train.py` |
| Baseline 2 (Mốc 2) — A: ViT-B MAE, SLO 2D | Test FairVision, n = 3.000; 5 seed | AUC 83,16 ± 0,36 | ES-AUC chủng tộc 74,10 ± 0,92 | `results/fairvision/vit_mae_slo/seed0..4/results.json` |
| Baseline 3 — B: hồi quy logistic không dùng ảnh (BCVA + CST) | OLIVES, 5 fold theo BN, 192 volume | AUC 0,860 [0,808; 0,908] (CI bootstrap theo BN) | bAcc 79,5%; AUC lần khám đầu 0,986, lần cuối 0,776 | `results/olives/olives_cv_results/` (baseline logistic) |
| Mô hình đề xuất (Mốc 3) — A: r3d_18 + FIS (thuộc tính chủng tộc, c = 0,5; cách cài của nhóm) | Test FairVision, n = 3.000; 3 seed | AUC 95,35 ± 0,17; hiệu cặp với baseline +0,28/+0,39/+0,44 (t cặp p ≈ 0,016). Bootstrap theo mẫu test (seed 1, 2): CI của phần lớn các hiệu chứa 0 | ES-AUC chủng tộc 89,62 ± 0,56 (p ≈ 0,10); Mean PSD 2,52 ± 0,22 (p ≈ 0,16); AUC Black 91,0 ± 0,1 | `results/fairvision/fis_r3d/seed{0,1,2}/results.json`; `results/fairvision/compare_fis_vs_baseline.csv`; `src/models.py` (FISLoss) |
| Mô hình đề xuất (Mốc 3) — B: ResNet-18 ImageNet trên B-scan, trung bình xác suất 49 B-scan/volume | OLIVES, 5 fold theo BN, 192 volume; 5 seed | AUC volume 90,6 ± 0,9; gộp 5 seed: 91,0 [86,0; 95,5] (CI bootstrap theo BN) | bAcc@0,5 82,8 ± 1,7; AUC lần đầu 97,6 ± 1,0; lần cuối 82,8 ± 1,2 | `src/olives_cv.py`; `results/olives/olives_cv_results/` |

Đọc kết quả: ở OLIVES, mô hình ảnh (AUC lần đầu 97,6) **chưa vượt** baseline không dùng ảnh BCVA + CST (98,6); ở lần cuối ngang BCVA + CST + biomarker (≈ 83). FIS cùng chiều có lợi ở cả 3 seed nhưng chưa đủ bằng chứng thống kê.

### B2. Ablation (Mốc 3)

Mô hình đầy đủ Nhánh A: r3d_18 Kinetics + FIS (AUC 95,35). Mô hình đầy đủ Nhánh B: ResNet-18 ImageNet, chia theo BN (AUC 90,6).

| Cấu hình (bỏ / đổi thành phần nào) | Metric chính | Chênh lệch so với mô hình đầy đủ | Nguồn |
|---|---|---|---|
| A: bỏ FIS (= baseline 1), 3 seed | AUC 94,98 ± 0,19; ES-AUC 87,61 | AUC −0,37; ES-AUC chủng tộc −2,01; Mean PSD +1,02 | `results/fairvision/compare_fis_vs_baseline.csv` |
| A: bỏ FIS và bỏ pretrain Kinetics, 1 seed | AUC 93,51 | −1,84 so với đầy đủ; so với baseline cùng seed giảm ≈ 1,4 (CI bootstrap theo mẫu test 0,6–2,3). Chỉ 1 seed, 5 epoch | `results/fairvision/r3d_scratch/seed0/results.json` |
| A: đổi OCT 3D sang SLO 2D (ViT-B MAE), 5 seed | AUC 83,16 ± 0,36 | −12,19 | `results/fairvision/vit_mae_slo/` |
| B: bỏ pretrain ImageNet, 1 seed | AUC volume 79,0; bAcc 67,7 | −11,6 AUC | `results/olives/olives_cv_results/` (run no-pretrain) |
| B: đổi chia theo BN sang chia theo mắt, 3 cách phân fold | AUC volume cao hơn hoặc bằng ở cả 3 cách, TB +0,9 (95% CI −1,0; +2,8); bAcc không nhất quán (−2,0; +0,35; +2,45) | +0,9 (gợi ý rò rỉ nhỏ, chưa chắc chắn) | `results/olives/olives_eyefold_results/`, `results/olives/olives_partitions_results/` |
| B: thay ảnh bằng 5 thống kê độ sáng B-scan (hồi quy logistic) | AUC 0,787 (mức B-scan) | Không so trực tiếp (mức B-scan, không phải volume) | `results/olives/olives_cv_results/` |

Chưa làm: ablation tiền xử lý Nhánh A (cắt phân vị, chuẩn hóa kiểu Kinetics, độ sâu 128) để giải thích phần chênh +1,3 điểm còn lại so với bài; AUC khi suy luận fp16.

### B3. Đối chiếu với y văn

- **So với #1 (FairVision, cùng dataset, cùng tập test cố định):** của nhóm 94,98 ± 0,19 so với 92,22 ± 0,53 (OCT 3D); FIS 95,35 so với 93,37. Không hoàn toàn công bằng vì: (1) kiến trúc khác (r3d_18 pretrain Kinetics so với 3D ResNet của bài); (2) nhóm thu nhỏ volume còn 64×128×128 và chỉ 5 epoch (bài: kích thước gốc, 50 epoch, 5 seed); (3) bài không mô tả tiền xử lý; (4) FIS là cách diễn giải của nhóm vì bài không nêu cách ước lượng OT và thang trọng số; (5) chưa xác minh split của nhóm trùng split của bài. Pretrain giải thích khoảng một nửa chênh lệch +2,8 (B2); phần còn lại chưa rõ. Với SLO thì nhóm thấp hơn bài 2,06 điểm (≈ 6 lần SD qua seed), nguyên nhân chưa tách.
- **So với #2 (OLIVES, cùng dataset):** ResNet-18 của nhóm bAcc 82,8 ± 1,7 so với 70,15 ± 4,69 của bài. Không so trực tiếp được: khác cách chia (5 fold theo BN so với theo mắt), khác đơn vị đánh giá (volume so với B-scan), có thể khác tiền xử lý và siêu tham số (phụ lục của bài không có). Quan trọng hơn: baseline BCVA + CST của nhóm đạt AUC 0,986 ở lần khám đầu, nên con số DR/DME của cả bài lẫn nhóm có thể chủ yếu phản ánh khác biệt giữa hai thử nghiệm (G4).
- **So với #3 (Tang 2021):** AUROC phát hiện DME 0,937–0,965 trên OCT. Không cùng bài toán (DME so với VTDR), khác nhãn (người chấm so với mã ICD), khác thiết bị và quần thể, và #3 có kiểm định ngoài trong khi nhóm chỉ có test nội bộ. Chỉ dùng để định vị mức độ khả thi, không xếp hạng.

### B4. Timeline đến khi hoàn thành

Kế hoạch gốc: `Ke_hoach_tien_do_DR_OCT_15_tuan.xlsx` (tuần 1 bắt đầu 07/09/2026). TV1 = 202414858 (Nhánh A), TV2 = 202414864 (Nhánh B), TV3 = 202414861 (đánh giá, dữ liệu, báo cáo). Việc đã xong giữ người đã làm; từ tuần 10, mỗi người phụ trách chính 5 việc, cộng 2 việc chung.

| Việc | Phụ trách (MSSV / vai trò) | Mốc (M3 tuần 10 · M4 tuần 12 · Final tuần 15) | Ngày dự kiến | Trạng thái (Chưa / Đang / Xong + bằng chứng) |
|---|---|---|---|---|
| Baseline 3D 3 seed + FIS 3 seed, bảng so sánh | TV1 | M3 | 08/11/2026 | Xong — `results/fairvision/compare_fis_vs_baseline.csv` |
| Trích 9.408 B-scan OLIVES, 5 fold theo BN, assert không trùng BN | TV2 | M3 | 08/11/2026 | Xong — `results/olives/manifest_olives_firstlast.csv`, `src/olives_cv.py` |
| ResNet-18 OLIVES 5 seed + baseline logistic không dùng ảnh | TV2 | M3 | 08/11/2026 | Xong (làm sớm) — `results/olives/olives_cv_results/` |
| **Nhánh A** | | | | |
| AUC suy luận fp16 so với fp32 (tiêu chí lệch < 0,005) | TV1 | M3 | 15/11/2026 | Chưa |
| Seed 3, 4 cho baseline và FIS (đủ 5 seed như bài) | TV1 | M4 | 22/11/2026 | Chưa |
| Ablation tiền xử lý (cắt phân vị, chuẩn hóa kiểu Kinetics, độ sâu 128) để giải thích +1,3 điểm còn lại | TV1 | M4 | 22/11/2026 | Chưa |
| Chuyển encoder OCT 3D FairVision → OLIVES (linear probe, fine-tune), đối chứng from-scratch và ImageNet | TV1 | M4 | 29/11/2026 | Chưa |
| Kiểm tra học tắt Nhánh A: mô hình chỉ dùng metadata, độ sáng | TV1 | Final | 06/12/2026 | Chưa |
| **Nhánh B** | | | | |
| Đọc file Summaries_DR_DME_Studies: kiểm tra BCVA/CST có là tiêu chí tuyển chọn không | TV2 | M3 | 15/11/2026 | Chưa |
| Phát hiện 5 biomarker OLIVES (IRF, DRT/ME, IRHRF, FAVF, PAVF), AUC/F1 kèm CI | TV2 | M4 | 22/11/2026 | Chưa (chờ GV duyệt đổi trọng tâm, B5) |
| MLP/logistic trên vector biomarker và (BCVA, CST), báo cáo riêng lần đầu và lần cuối | TV2 | M4 | 22/11/2026 | Chưa |
| Áp mô hình biomarker OLIVES lên volume FairVision; đánh giá lệch miền | TV2 | M4 | 29/11/2026 | Chưa |
| Kiểm định ngoài (Kermany/Duke) hoặc ghi thành hạn chế | TV2 | Final | 06/12/2026 | Chưa |
| **Đánh giá, dữ liệu, báo cáo** | | | | |
| Bootstrap CI theo BN cho AUC tổng và từng nhóm (Nhánh A) | TV3 | M3 | 15/11/2026 | Chưa |
| Calibration (đường cong, in-the-large, slope) + Brier kèm CI, cả hai nhánh | TV3 | M3 | 15/11/2026 | Chưa |
| Mốc hồi quy logistic Nhánh A (tuổi, giới, chủng tộc, không dùng ảnh) | TV3 | M4 | 22/11/2026 | Chưa |
| Checksum (`data/CHECKSUMS.sha256`), kiểm MD5 OLIVES, datasheet hai dataset | TV3 | M4 | 29/11/2026 | Chưa |
| Điền checklist TRIPOD+AI (`report/tripod_ai_checklist.md`); tính cỡ mẫu theo Riley | TV3 | Final | 13/12/2026 | Chưa |
| **Việc chung** | | | | |
| Commit toàn bộ code và output lên fork, ghi `pip list` | TV3 chủ trì; TV1, TV2 đưa output của nhánh mình | M3 | 09/11/2026 | Đang |
| Đọc toàn văn bài trong A2, cập nhật `Read_Status` | TV1, TV2, TV3 (mỗi người 4 bài, xem A2) | M3 | 15/11/2026 | Chưa |
| Báo cáo cuối, slide, demo, Pull Request cuối | TV1: phương pháp và kết quả Nhánh A, demo; TV2: dữ liệu, Nhánh B; TV3: tổng quan, đánh giá, tự thẩm định, ghép báo cáo và PR | Final | 20/12/2026 | Chưa |

### B5. Rủi ro / đang vướng / câu hỏi cho GV

- **Rủi ro lớn nhất (Nhánh B):** nhãn DR/DME của OLIVES trùng với tên thử nghiệm; BCVA + CST đã cho AUC 0,986 ở lần khám đầu. Câu hỏi: GV có đồng ý chuyển trọng tâm OLIVES sang phát hiện biomarker, giữ DR/DME làm bài toán đối chiếu không?
- Tiêu chí tuần 10 "bAcc OLIVES trong ±1 SD của bài" không còn phù hợp (kết quả cao hơn bài và khác quy trình). Đề xuất đổi thành so với các mốc đối chứng (CST-only, độ sáng-only) và báo cáo riêng lần đầu và lần cuối. GV có đồng ý không?
- Chia theo BN thay vì theo mắt như kế hoạch (bằng chứng ở B2) có được chấp nhận không?
- FIS là cách diễn giải của nhóm, không phải tái lập chính xác: có chấp nhận được không?
- Bằng chứng FIS yếu (3 seed, nhóm Black 59 ca dương, Asian 16 ca dương ở test). Ở ngưỡng cố định (Youden trên val), chênh lệch độ nhạy Black–White không giảm với FIS.
- Rủi ro quy trình: output đang nằm ở Kaggle Output và Google Drive; số nào chưa commit vào repo thì không được tính.


## C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI

### C1. FAIR — dữ liệu

| Mục | Trả lời | Bằng chứng |
|---|---|---|
| Nguồn, phiên bản, ngày tải; checksum file dùng để huấn luyện | **FairVision-DR:** Harvard Ophthalmology AI Lab, trang https://ophai.hms.harvard.edu/datasets/harvard-fairvision30k; thư mục DR (~40–52 GB);  **có checksum** cho `dataset.zip` và các cache `.npy` (chỉ có hàm `check()` kiểm tra kích thước). **OLIVES:** Zenodo, DOI 10.5281/zenodo.7105232, bản v2 (09/06/2022); MD5 công bố: `OLIVES.zip` e08f4198aa919d6900bd30525c137933, `OLIVES_Dataset_Labels.zip` e0b14b14f457e4abcafafdd60b8d3952; nhóm tự kiểm MD5 | Trang dataset; trang Zenodo; sẽ thêm `data/CHECKSUMS.sha256` (sha256 của zip gốc, `slo_224/*.npy`, `3d_d64_s128/*.npy`, `olives_bscan224.npy`) |
| Giấy phép / DUA, căn cứ được phép dùng | FairVision: CC BY-NC-ND 4.0 (phi thương mại, không phân phối bản phái sinh), nên cache thu nhỏ để Private trên Kaggle và **không đưa ảnh vào repo**. OLIVES: CC BY 4.0 (trang Zenodo) | Dataset card FairVision; trang Zenodo |
| Datasheet: quần thể, tiêu chí chọn/loại, định nghĩa và đơn vị biến, giới hạn | Đã có mô tả tương đương datasheet trong báo cáo tổng hợp (mục 2: nguồn, đạo đức, thiết bị, nhân khẩu, định nghĩa nhãn, mã hóa biến, hạn chế). Chưa theo đúng mẫu Gebru; thiếu tiêu chí chọn/loại của FairVision (bài không nêu) và đơn vị CST (bài OLIVES không ghi) | `report/` [CẦN ĐIỀN tên file sau khi đưa báo cáo vào repo] |
| Không có định danh bệnh nhân | Cả hai dataset đã ẩn danh từ nguồn (FairVision: IRB, ẩn danh; OLIVES: không có thông tin nhận dạng theo HIPAA). Repo chỉ chứa mã, manifest ID ẩn danh và kết quả tổng hợp, không chứa ảnh | Bài gốc #1, #2; `.gitignore` |

### C2. Hướng dẫn báo cáo

- Câu hỏi nghiên cứu của nhóm: Từ một khối OCT 3D (và ảnh SLO) chụp tại một lần khám, mô hình học sâu phân biệt người có DR đe dọa thị lực (VTDR: severe NPDR hoặc PDR) với người không có tốt đến mức nào, và hiệu năng có đồng đều giữa các nhóm chủng tộc, giới, dân tộc không? Nhánh B: từ B-scan OCT, nhận diện DR/DME và biomarker.
- Hướng dẫn báo cáo phù hợp (TRIPOD+AI / STARD-AI / DECIDE-AI) và lý do (Phụ lục §3.2): **TRIPOD+AI**, vì nhóm *phát triển và kiểm định nội bộ* một mô hình dự đoán chẩn đoán (huấn luyện, so kiến trúc, FIS, chọn ngưỡng), không phải đánh giá độ chính xác của một xét nghiệm AI đã khóa so với chuẩn tham chiếu (STARD-AI), cũng không phải đánh giá lâm sàng khi bác sĩ dùng công cụ (DECIDE-AI). Phần độ nhạy/đặc hiệu tại ngưỡng sẽ tham khảo thêm STARD-AI.
- Số mục checklist đã đáp ứng / tổng số mục; các mục còn thiếu: **chưa điền checklist chính thức** (27 mục), nên chưa có con số. Rà soát sơ bộ theo chủ đề: đã có nguồn dữ liệu, định nghĩa kết cục và biến dự báo, cách chia, phương pháp huấn luyện, chỉ số công bằng, mã nguồn. Còn thiếu chắc chắn: lý giải cỡ mẫu, calibration, xử lý dữ liệu thiếu (cần nêu dù FairVision không thiếu ảnh), CI cho chỉ số chính Nhánh A, phê duyệt đạo đức/căn cứ dùng dữ liệu viết thành mục riêng, đăng ký/protocol. Sẽ lưu tại `report/tripod_ai_checklist.md`.
- Kết cục, nhãn, thời điểm dự đoán T0, các biến có sẵn tại T0:
  - Kết cục (A): VTDR nhị phân, `dr_subtype` ∈ {severe.npdr, pdr} = 1; {no.dr.diagnosis, not.in.icd.table, mild.npdr, moderate.npdr} = 0. Nguồn nhãn: mã ICD trong hồ sơ. Không dùng `dr_class` (nhãn 3 lớp khác).
  - Kết cục (B): DR (PRIME) hoặc DME (TREX-DME), gán theo thử nghiệm; biomarker nhị phân trên từng B-scan do grader mù thông tin lâm sàng gán.
  - T0: thời điểm chụp OCT tại lần khám.
  - Biến tại T0: (A) khối OCT 128×200×200, ảnh SLO 200×200. Chủng tộc, giới, dân tộc có tại T0 nhưng **chỉ dùng để đánh giá công bằng và tính trọng số loss FIS khi huấn luyện**, không phải đầu vào khi suy luận. (B) 49 B-scan, BCVA và CST đo cùng lần khám.
  - Điểm cần làm rõ: thời điểm ghi mã ICD so với lần chụp không được dataset nêu, nên chưa chắc nhãn phản ánh tình trạng *tại* T0.

### C3. PROBAST+AI — tự thẩm định dự án của nhóm

| Miền | Nguy cơ sai lệch (thấp / cao / không rõ) | Căn cứ trong repo (file, dòng) | Việc sẽ làm để giảm nguy cơ |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | A: không rõ (tiêu chí chọn/loại của dataset không được công bố). B: cao — 87 BN của hai thử nghiệm khác nhau, không phải quần thể sàng lọc | `src/data.py` (đọc `data_summary_dr.csv`, cột `use` cho split) [dòng: điền sau commit]; `results/olives/manifest_olives_firstlast.csv` | Ghi rõ quần thể và giới hạn trong datasheet; không suy rộng ra sàng lọc cộng đồng hay bệnh nhân Việt Nam |
| Biến dự báo | Thấp–không rõ. Tiền xử lý min-max **theo từng ảnh/volume** và chuẩn hóa ImageNet là hằng số, nên không fit trên toàn bộ dữ liệu; thiết bị chụp FairVision không rõ | `src/cache_fv_zip.py` (min-max, thu nhỏ); `src/data.py` (chuẩn hóa) [dòng: điền] | Kiểm tra học tắt: mô hình chỉ dùng metadata/độ sáng (đã làm cho OLIVES: AUC 0,787 mức B-scan; chưa làm cho FairVision) |
| Kết cục (chú ý incorporation bias) | **Cao.** A: nhãn ICD do bác sĩ ghi sau khi xem ảnh, có thể đã xem chính OCT này → nhãn không độc lập với đầu vào. B: nhãn DR/DME = tên thử nghiệm; nếu CST/BCVA là tiêu chí tuyển vào TREX-DME thì baseline BCVA + CST (AUC 0,986 lần đầu) bị incorporation bias, và mô hình ảnh có thể học "độ dày/phù" thay vì "DR so với DME" (giả thuyết, chưa kiểm) | `src/data.py` (ánh xạ `dr_subtype` → nhãn) [dòng: điền]; `src/olives_cv.py` (nhãn từ tên thử nghiệm) [dòng: điền] | Đọc Summaries_DR_DME_Studies để xác nhận tiêu chí tuyển; báo cáo riêng lần khám đầu/cuối; chuyển sang biomarker (nhãn do grader mù gán); ghi rõ hạn chế nhãn ICD |
| Phân tích (chia theo bệnh nhân, fit chỉ trên train, cỡ mẫu, dữ liệu thiếu) | **Cao.** Điểm tốt: A một mẫu/BN, split có sẵn; B 5 fold theo BN có assert (8/9 BN hai mắt sẽ bị tách nếu chia theo mắt); chọn epoch và ngưỡng trên val. Điểm yếu: (1) chưa có calibration, Brier; (2) chưa có CI theo BN cho AUC tổng Nhánh A; (3) nhiều cấu hình được báo cáo trên test → nguy cơ chọn mô hình theo test; (4) nhóm nhỏ (Asian 16 ca dương ở test); (5) OLIVES 87 BN, ngưỡng chọn trên val dao động 0,002–0,88; (6) chưa có tính toán cỡ mẫu | `src/train.py` (chọn epoch theo val AUC) [dòng: điền]; `src/utils.py` (Youden trên val) [dòng: điền]; `src/olives_cv.py` (assert BN không trùng giữa fold) [dòng: điền] | Thêm calibration (đường cong, in-the-large, slope) + Brier kèm bootstrap CI; khóa cấu hình trước khi xem test, ghi rõ cấu hình nào được chọn trên val; bootstrap CI cho từng nhóm; dùng AUC và bAcc@0,5 làm chính cho OLIVES |

Tính áp dụng (quần thể, bối cảnh dùng mô hình): người trưởng thành có đái tháo đường được chụp OCT tại một hệ thống y tế Hoa Kỳ (A) và bệnh nhân thử nghiệm DR/DME tại một phòng khám Texas (B). Mô hình mới ở mức kiểm định nội bộ, chưa áp dụng được cho sàng lọc ở Việt Nam: khác quần thể (Asian chỉ 7,7%), khác máy OCT, nhãn ICD, chưa có calibration và kiểm định ngoài.

### C4. Bảng kiểm nhanh (Phụ lục §7)

| Mục | Đạt / Chưa | Bằng chứng |
|---|---|---|
| Datasheet | Chưa (một phần) | Có mô tả dữ liệu chi tiết trong báo cáo tổng hợp, chưa theo mẫu datasheet; thiếu tiêu chí chọn/loại FairVision |
| Phiên bản + checksum dữ liệu | Chưa | OLIVES có DOI, phiên bản v2 và MD5 công bố nhưng nhóm chưa tự kiểm; FairVision chưa ghi phiên bản, ngày tải, checksum |
| Không định danh; căn cứ được phép dùng dữ liệu | Đạt | Hai dataset đã ẩn danh; CC BY-NC-ND 4.0 (FairVision), CC BY 4.0 (OLIVES); không đưa ảnh vào repo |
| Chọn đúng hướng dẫn báo cáo + checklist đã điền | Chưa (đã chọn TRIPOD+AI, chưa điền checklist) | C2 |
| Định nghĩa kết cục, nhãn, T0 | Đạt (có điểm cần làm rõ) | C2; thời điểm ghi mã ICD so với T0 chưa rõ |
| Chia theo bệnh nhân; tiền xử lý fit chỉ trên train | Đạt | A: một mẫu/BN, split có sẵn; B: 5 fold theo BN có assert; tiền xử lý theo từng ảnh, không fit thống kê; epoch và ngưỡng chọn trên val. [CẦN XÁC NHẬN: hồi quy logistic OLIVES có chuẩn hóa fit trong từng fold không — kiểm `src/olives_cv.py`] |
| Mô hình mốc hồi quy logistic (hoặc mốc phù hợp, nêu lý do) | Đạt cho B, Chưa cho A | B: logistic trên BCVA + CST, biomarker, độ sáng. A: chưa có mốc logistic; đề xuất logistic trên tuổi, giới, chủng tộc (đặc trưng không dùng ảnh) để đo giá trị bổ sung của OCT |
| AUC + calibration (đường cong, in-the-large, slope) + Brier, kèm 95% CI | Chưa | Có AUC; CI chỉ có ở Nhánh B; chưa có calibration và Brier ở cả hai nhánh (điểm yếu lớn nhất, tuần 10–13) |
| Cỡ mẫu có đủ không; giới hạn về tính áp dụng | Chưa (một phần) | Đã nêu giới hạn (C3); chưa tính cỡ mẫu theo Riley. Test FairVision ≈ 261 ca dương (8,7% × 3.000), nhưng nhóm Asian chỉ 16 ca dương; OLIVES 87 BN |

## D. Khai báo dùng AI

Trong quá trình thực hiện dự án, nhóm đã dùng các công cụ AI như ChatGPT và Claude để hỗ trợ tìm tài liệu liên quan, tạo hình minh họa, sửa lỗi trong văn bản và xử lý thông tin. Tuy vậy, mọi quyết định quan trọng, bao gồm việc chọn và tiền xử lý dataset, đều do nhóm đưa ra và nhóm chịu toàn bộ trách nhiệm. Nhóm kiểm chứng lại thông tin và tài liệu do AI cung cấp, không đưa vào thông tin sai hoặc nguồn không chính thức. Đặc biệt, nhóm tự kiểm tra dữ liệu để bảo đảm kết quả nhất quán với kết quả của các bài báo gốc đã dùng các dataset này.

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| ChatGPT, Claude | Tìm tài liệu liên quan và tóm tắt để dựng ma trận 40 bài | Mỗi bài có DOI hoặc link truy được; DOI, tác giả, năm, tạp chí của #3–#6 đối chiếu qua Crossref, số liệu tóm tắt của #7–#9 đối chiếu với trang nhà xuất bản; số kết quả ở A1 là số chạy lại trực tiếp trên PubMed. Số liệu A2 hiện lấy từ tóm tắt; đọc toàn văn theo phân công ở A2 |
| ChatGPT, Claude | Tạo hình minh họa cho slide | Chỉ dùng làm minh họa, không dùng làm dữ liệu hay bằng chứng kết quả |
| ChatGPT, Claude | Sửa lỗi văn bản; soạn bản nháp báo cáo tiến độ  | Từng thành viên rà lại phần mình phụ trách (xem phần thành viên); mọi con số trong B1, B2 phải truy được về file trong `results/` |

## E. Biên bản chạy công cụ kiểm tra (08/12/2026)

Biên bản ghi trạng thái repo tại ngày 08/12/2026, mốc M4. Trong phần này, "File này" là biên bản, và "mục 2", "mục 3" là E2, E3.

- Đề tài: Phân loại nguy cơ bệnh võng mạc đái tháo đường từ ảnh SLO/OCT (Harvard-FairVision, OLIVES)
- Thành viên (MSSV): 202414858, 202414861, 202414864
- Ngày kiểm tra: 2026-12-08
- Công cụ: `scripts/validate_submission.py`; `scripts/review_project.py` v1.0.0 (`--milestone m4`, chạy offline, chưa dùng `--online`)

Biên bản này ghi kết quả chạy công cụ trên thư mục nộp sau khi sửa theo nhận xét của giảng viên, và những việc nhóm **chưa** làm được. Đây không phải điểm.

### E1. Việc đã sửa theo nhận xét

| Nhận xét | Đã làm | Kiểm chứng |
|---|---|---|
| `submission.json`: `group_code` sai, thiếu `milestone` | `group_code` = `nhom14`; thêm `"milestone": "m4"`; `topic_id` giữ `2.2`; `topic_slug` viết thường để khớp tên thư mục; bỏ danh sách `artifacts` trỏ tới file không tồn tại | `validate_submission.py` → `[PASSED]`; `review_project.py` không còn cảnh báo tên thư mục ≠ `<topic_slug>_<group_code>` |
| Thân PR là mẫu trắng | Điền thư mục, đề tài, mốc, kết quả validator, checklist trung thực, giải trình | `--pr-body`: 6/12 mục checklist đã đánh dấu (các mục còn lại là hạn chế thật, xem mục 3) |
| Thiếu file kiểm tra lần 2 | File này | — |
| Thiếu `requirements.txt` | Thêm; **chưa cố định phiên bản** (xem mục 3) | `F.REQUIREMENTS` |
| Thiếu `.bib` | `report/references.bib`: 36 mục theo đúng danh mục [1]–[36] của báo cáo | `review_project.py` đọc được 36 mục .bib |
| Thiếu file kết quả | `results/` (7 CSV + README) và `src/Code/04_verify_results.py` | Script tính lại TB ± SD từ từng seed: tất cả khớp bảng tổng hợp |
| `report/` chỉ có bài IEEE | Thêm báo cáo đầy đủ `report/do_an_dr_slo_oct_nhom14.docx` | Công cụ nay đọc 2 tài liệu báo cáo |
| README | Cập nhật cấu trúc thư mục, lệnh chạy, hạn chế; sửa đường dẫn viết hoa cũ và SD của xếp chồng baseline (0,27 → 0,25 theo tính lại từ Bảng 4.15) | — |

### E2. Kết quả `review_project.py` (m4)

✅ 16 · ⚠️ 10 · ❌ 2 · 👤 3 · ➖ 5; không có vấn đề nghiêm trọng (rò rỉ, dữ liệu định danh, sao chép cao).

Còn ❌:
- `M1.LIT_MATRIX` — công cụ không nhận ra bảng so sánh y văn. Báo cáo có bảng đối chiếu các bài liên quan ở Chương 2; nhóm coi đây có thể là dương tính giả và nhờ giảng viên xác nhận.
- `M4.XAI` — **đúng**: đồ án chưa làm Grad-CAM/saliency (báo cáo nêu rõ ở Mục 4.3 và Chương 5).

Còn ⚠️: `S.MANIFEST` (đề tài 2.2 chưa có file trong `rubric/topics/`), `M1.EDA`, `M2.SPLIT_ASSERT`, `M2.PREPROCESS`, `M2.PR`, `M3.PROPOSED`, `M3.REGULARIZATION`, `M3.TRACKING`, `M4.ERROR_ANALYSIS`, `I.CITATION_INTEGRITY`.

### E3. Việc chưa làm được (nêu thẳng)

1. **Mã huấn luyện chưa có trong repo.** Mã nền `oct_dr_pipeline_v7/proj/*.py` (train.py, models.py, ...) và các cell chạy OCT 3D / FIS / OLIVES ResNet-18 nằm trong dataset và notebook Kaggle của nhóm. `src/Code/` mới có mã vá, chạy lại SLO, phân tích thống kê và vẽ hình. Cách lấy mã: `src/Code/README.md`, mục 2.
2. **Phiên bản thư viện chưa được ghi lại** lúc chạy (báo cáo, Chương 3 và 5). `requirements.txt` vì vậy chưa cố định phiên bản; cần thay bằng `pip freeze`/`pip_freeze_full.txt` từ `code_snapshot.zip` khi có.
3. **DOI chưa xác minh**: 35/36 mục `.bib` chưa có `doi`; [4] và [10] báo cáo tự đánh dấu cần đối chiếu với bản gốc. Cần chạy `review_project.py --online`.
4. **Chưa có `assert` Train ∩ Test = ∅** theo mã bệnh nhân trong mã nộp, dù việc chia tập là theo bệnh nhân.
5. **Chưa có Grad-CAM**; phân tích lỗi mới ở mức nhóm/ngưỡng (Mục 4.6.3), chưa ở mức từng ảnh. Không báo cáo F1.
6. **`results/` chép từ báo cáo**, không phải đầu ra máy sinh; đầu ra gốc (`results_*.zip`) nằm trên Drive.
7. **AI Disclosure**: báo cáo chưa có mục tuyên bố sử dụng AI và repo chưa có `docs/ai_disclosure_log.md`.
