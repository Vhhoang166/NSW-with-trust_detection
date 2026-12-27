# Week 4 Part 1 — Validation

Kiểm tra ngày 2026-10-10. Nguồn: hai file Week 3; bản mới và toàn bộ kết
quả nằm trong `code/week 4`. Không sửa Week 3 hoặc repo SuMPE.

## Chạy đã hoàn tất

```bash
python3 -m unittest discover -s tests -v
python3 NSW_FrankWolfe_experiment.py --quick --output-dir outputs_smoke
python3 NSW_FrankWolfe_experiment.py
python3 validate_outputs.py outputs_central_byzantine
```

Môi trường: Python 3.13.2, NumPy 2.3.4, Matplotlib 3.10.7, macOS arm64.
20 tests đạt. Smoke chạy đủ bốn controls; default chạy 2.000 rounds ×
10 trials × 4 controls, chỉ Byzantine. Runner simulation/export mất khoảng
28 giây trên máy này, rồi hoàn tất tám figures.

Metadata có toàn bộ configs và SHA-256 của hai file Week 3/Week 4.
Đã xác nhận các source vẫn khớp hash của lượt chạy đầy đủ.

## Các kiểm tra theo yêu cầu

| Yêu cầu | Bằng chứng |
|---|---|
| Giữ 10 legitimate/4 malicious và defaults cũ | Test defaults Week 3 bằng defaults Week 4 |
| Giữ valuations, attacker và allocator | Test AST code các hàm và `MaliciousAgent` không đổi; controls none/oracle/truthful cho reports/allocation/utility giống từng round với Week 3 |
| Một central detector, không self-exception | Tất cả 14 IDs có β/history; không còn detectors dictionary hoặc last_votes |
| Chính xác một observation/agent/round | Test đếm generator calls; kiểm tra mỗi agent đủ 2.000 observations từ CSV đầy đủ |
| β bằng tổng raw observations | Test và completion assertion; kiểm tra độc lập CSV có max sai số bằng 0 |
| Detector chỉ nhận observations | Replay inference từ vector observations tái hiện flags của từng round; API không nhận attack flags/identity/probability |
| Gap/threshold thay majority vote | Kiểm tra tất cả post gaps và strict flag rule trong CSV; không có vote columns |
| Agents bị excluded nhận 0 allocation | Kiểm tra 159.943 excluded agent-rounds, không có dòng allocation khác 0 |
| Allocation đúng unit budget | Kiểm tra 80.000 round/control; max sai số 1.11e−16 |
| Ground truth tách khỏi inference | Observations không chứa truth columns; probability và realized prefix fraction được kiểm tra riêng |
| Figures không cần attack mode khác | Tám figures tạo thành công với Byzantine riêng; figure 6 là β/gap/threshold |

Mỗi bảng observations, agent trace và ground truth có 1.120.000 dòng.
Chi tiết máy đọc được nằm trong
[full_output_validation.json](full_output_validation.json).
Log chạy nằm trong [full_run.log](full_run.log).

## Kết quả baseline, không retune threshold

Mean qua 10 trials ở round 2.000:

| Control | Online/offline NSW ratio | Final detection rate | Final FPR |
|---|---:|---:|---:|
| none | 0.50335 | 1.00 | 0.00 |
| detector | 0.67280 | 1.00 | 0.00 |
| oracle | 0.67705 | 1.00 | 0.00 |
| truthful | 0.52858 | 0.00 | 0.00 |

Detection metrics ở none/oracle là outputs của cùng central detector chạy
để đánh giá, không phải gate của các controls ấy. Truthful không tấn công;
malicious identities vẫn là nhãn đánh giá từ setup cũ, nên detection rate
ở control này không phải thước đo khả năng phát hiện attack đang xảy ra.

Với detector gate, mean false exclusions tích lũy là **56,1 legitimate
agent-rounds/trial**, dù final FPR bằng 0. Stable exact labels bắt đầu
trong khoảng round 45–311 tùy seed (mean 124,5). Vì vậy không suy ra
threshold phù hợp ở mọi round chỉ từ final metrics. Giữ ngưỡng cũ để
đánh giá riêng ảnh hưởng centralized observations.

## Phạm vi

Part 1 có cumulative-trust gate. `attack_rate_estimates[j]` vẫn `None`.
Chưa thêm SuMPE và chưa chạy Burst/Poison/Mimicry/Compound. Observation
channel giữ giả định noisy verification từ Week 3, không được trình bày
như một sensor thực. Oracle/true values và nguồn synthetic predictions
vẫn có vai trò đánh giá như Week 3.

Các kết quả này xác nhận mốc Part 1 và các seeds đã kiểm tra. Không
tuyên bố detection hoàn hảo cho mọi seed hoặc bảo đảm NSW khi eligibility
thay đổi. Xem [README](../README.md) để chạy lại và đọc từng bảng output.
