# Bài kiểm tra — nhom14

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú (che tên, định dạng...) |
|---|---|---|---|---|---|
| KT1 | kiem_tra_lan_1.pdf (kèm .docx) | [ĐIỀN] | MS Teams + Drive 02 Report/ | [ĐIỀN: link Drive] | **Viết lại ngày 28/12/2026** theo đề tài DR, thay cho bản 13/10/2026 về Alzheimer. Dùng MSSV, không có họ tên |
| KT2 | kiem_tra_lan_2.md | [ĐIỀN] | [ĐIỀN: nhánh] | [ĐIỀN: SHA 40 ký tự] | **Bản hợp nhất ngày 28/12/2026:** bài KT2 (A–D) và biên bản validator 08/12/2026 (E), thay cho `report/kiem_tra_lan_2.md`. Thay đổi ghi ở đầu file |
| KT3 | kiem_tra_lan_3.md | [ĐIỀN] | fork, nhánh [ĐIỀN] | SHA ghi trong comment xác nhận | |

Nhóm đổi đề tài từ Alzheimer sang bệnh võng mạc đái tháo đường và viết lại KT1. Giải thích ở KT3, đầu Phần 0 và mục 0.2, dòng 1.

`dmp.json` là bản máy đọc được của KT3 mục D2, theo RDA DMP Common Standard 1.2. Lệnh kiểm tra:

```bash
pip install jsonschema
curl -LO https://raw.githubusercontent.com/RDA-DMP-Common/RDA-DMP-Common-Standard/master/examples/JSON/JSON-schema/1.2/maDMP-schema-1.2.json
python -m jsonschema -i dmp.json maDMP-schema-1.2.json   # không in lỗi = hợp lệ
```
