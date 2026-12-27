# Week 4.5 — Part 2: validation và kết quả

Ngày kiểm tra: 2026-10-10. Bắt đầu từ `code/week 4`; code, tests và
validator được copy sang `code/week 4.5`, không copy outputs lớn.
Week 4 và repo SuMPE nguồn giữ nguyên. Xác nhận hai file Week 4 khớp
hash trước copy, lưu trong [source_provenance.json](source_provenance.json).

## Paper và yêu cầu đã đối chiếu

Paper địa phương: `Paper/Mixture Proportion Estimation Beyond
Irreducibility.pdf`, arXiv:2306.01253v1, 21 trang. Đối chiếu Sec.3,
Theorem 3.2, Corollary 3.3, Eq.(7), Algorithm 1 và Algorithm 4 trong
Appendix B.2. Bản yêu cầu Phần 2 được lưu nguyên văn trong
[REQUEST.txt](REQUEST.txt).

Đúng mapping: H=no attack, G=attack, F_j=(1-p_j)H+p_jG. Adapter TIcE
nhận H target=0, F target=1 và chuẩn hóa kappa_H=1-alpha_negative.
SuMPE giữ H, rejection-sample F_j, tính c từ số F giữ lại, trả về
`p_hat = 1 - c_hat * kappa_retained`. Correction không thực hiện trên
attack proportion sau complement.

Oracle dùng posterior đúng trên toàn support, kể cả atom 0/1 của clipped
Gaussian. Population identity `a*f=(1-p)*h`, retained F=H, c=1-p được
kiểm tra bằng tích phân và khối xác suất endpoint. Learned histogram
posterior không được tuyên bố là posterior upper bound có chứng nhận.

## Các kiểm tra hoàn tất

- **38 tests đạt** trong [tests.log](tests.log).
- Kiểm tra defaults, valuations, prediction, attacker, online allocator
  và offline Frank-Wolfe giữ nguyên so với Week 4. Các controls none,
  oracle và truthful cho reports/allocation/utility giống từng round.
- H reference và labeled H/G có streams độc lập; không lấy từ evaluation
  hoặc chọn các agents beta cao.
- Test convention/targets TIcE, trạng thái RNG được khôi phục,
  correction trước complement, all-accept equivalence và seeded repeatability.
- Test oracle posterior/endpoint atoms, exact population identity và
  Monte Carlo retention. Test learned prior adjustment với source balance
  khác target, không sử dụng oracle trong estimated path.
- Test warm-up/checkpoints, per-agent histories, giữ decision giữa
  checkpoints và sau lỗi với status stale, không gán rate=0 khi lỗi.
- Test đủ observations, beta là tổng raw data và excluded agents tiếp
  tục có observations. Subsampling không xóa lịch sử hoặc tính lại beta.
- Default rate benchmark chạy trước NSW, thresholds được chọn trên
  calibration trials độc lập rồi cố định. Kiểm tra bytecode và dependencies
  bằng `compileall`/`pip check` hoàn tất.

## Quy mô và outputs

Môi trường cô lập: Python 3.13.2, NumPy 2.3.4, SciPy 1.16.3,
Matplotlib 3.10.7, bitarray 3.11.0 trên macOS arm64. Dependencies frozen
ở [requirements-lock-macos-py313.txt](../requirements-lock-macos-py313.txt).

Default calibration: 4.000 reference H, 4.000 labeled H và 4.000 labeled G;
8 trials mỗi rate 0/.1/.3/.75, 200 observations/trial. Thresholds:

| Method | Tau cố định |
|---|---:|
| Original TIcE MPE | 0.09 |
| Estimated SuMPE | 0.13 |
| Oracle SuMPE benchmark | 0.15 |

Decision strict p_hat>tau. Label calibration là true rate>.2, candidate
tau từ .05 đến .95; empirical calibration FPR constraint .05.
Đây là lựa chọn nghiên cứu, không phải tham số được paper xác định.
Calibration còn có một failed estimate ở learned SuMPE; failure được
ghi là abstention và tính là không detect, không bị bỏ khỏi denominator.

Rate benchmark có 5 rates (0/.1/.25/.5/.75) × 5 trials × 3 checkpoints
(200/400/500) × 3 methods: **225 estimates**, mỗi rate/agent có raw
history riêng, không pooled. NSW sau đó chạy 500 rounds × 3 trials ×
5 gates: **15 runs**, 105.000 dòng mỗi agent/observation/ground-truth table
và 588 inference checkpoints.

CSV độc lập đã qua [output_validation.json](output_validation.json):

- Đúng 500 observations cho từng agent/run, beta sum error bằng 0.
- Cùng observation streams qua cả năm paired gates.
- Kiểm tra 7.500 rounds; max budget error khoảng 1.11e-16.
- 19.653 excluded agent-rounds, không có allocation khác 0.
- Đúng per-agent F count, reference size, c denominator, correction và
  complement. Ground truth không có trong observations/inference checkpoints.

Nhánh optional oracle SuMPE gate cũng đã chạy với 250 rounds × 1 trial;
[oracle_output_validation.json](oracle_output_validation.json) xác nhận
28 checkpoints, đầy đủ histories và budget/exclusion. Nhánh này dùng true
priors nên được đánh dấu benchmark, không nằm trong comparison learned mặc định.
Logs: [final_run.log](final_run.log), [oracle_gate.log](oracle_gate.log).

## Kết quả rate tại 500 observations

Mỗi method có 25 estimates thành công ở checkpoint 500:

| Method | Rate MAE | DR, true rate>.2 | FPR, true rate=0 | FPR, true rate<=.2 |
|---|---:|---:|---:|---:|
| Original TIcE MPE | 0.24455 | 53.33% | 20.00% | 20.00% |
| Estimated SuMPE | 0.05747 | 93.33% | 0.00% | 20.00% |
| Oracle SuMPE benchmark | 0.02236 | 100.00% | 0.00% | 10.00% |

Các percentages có mẫu đánh giá nhỏ: 5 no-attack cases và 15 positive
cases mỗi checkpoint, không phải bảo đảm tổng quát. Checkpoint 200 có
1/25 learned estimate thất bại vì retained samples<30; coverage 96%.
MAE chỉ tính trên estimates hợp lệ và đi cùng coverage. Detection metrics
tính failure là abstention/không detect. Checkpoints 400/500 có coverage
100% cho cả ba methods.

**EM prior alone có MAE 0.04283 tại checkpoint 500**, thấp hơn learned
SuMPE 0.05747 trên cùng 25 cases. Vì learned acceptance đã dùng thêm
labeled G để fit unknown prior, kết quả này không chứng minh subsampling
cải thiện hơn EM alone. Original MPE chỉ có H; learned method có thông
tin calibration mạnh hơn. Diagnostic này được lưu trong `em_prior_mae`
và figure 9 để tránh quy cải thiện cho sai nguyên nhân.

Chi tiết: [rate_summary.csv](../outputs_week45/rate_benchmark/rate_summary.csv),
[rate_estimates.csv](../outputs_week45/rate_benchmark/rate_estimates.csv).

## NSW và detection tại round 500

Mean qua 3 paired trials, legitimate/malicious=10/4, true Byzantine rate=.75:

| Gate | Online/offline NSW | Final DR | Final FPR | False exclusion agent-rounds/trial |
|---|---:|---:|---:|---:|
| No gate | 0.50918 | 100% | 0% | 0 |
| Central cumulative trust | 0.66539 | 100% | 0% | 42.33 |
| Central original MPE | 0.54121 | 100% | 13.33% | 334.67 |
| Central estimated SuMPE | 0.57309 | 100% | 6.67% | 234.00 |
| Oracle identity gate | 0.67768 | 100% | 0% | 0 |

No-gate/oracle vẫn theo dõi cumulative detector để đánh giá; flags ấy
không quyết định exclusion của hai controls. Rate gates chỉ bắt đầu sau
200 observations, còn cumulative gate có thể hoạt động ngay. Vì thế NSW
comparison còn phản ánh latency và false exclusions, không chỉ rate MAE.
Estimated SuMPE tốt hơn original TIcE ở sample này nhưng **chưa tốt hơn
cumulative-trust baseline về NSW**. Không retune thresholds theo kết quả đó.

Trong 294 learned NSW checkpoints, 288 thành công, 5 failed do retained
samples<30, 1 `no_retained_samples` khi learned prior đạt 1. Cả sáu lỗi
được lưu, không giả lập rate=0; trước estimate đầu tiên chưa flag, sau
estimate hợp lệ thì giữ last valid decision và ghi tuổi/status. Tới round
500 cả 14 agents ở cả ba trials đều có estimates hợp lệ.

Chi tiết: [trial_summary.csv](../outputs_week45/trial_summary.csv),
[rate_checkpoints.csv](../outputs_week45/rate_checkpoints.csv),
[rate_evaluation.csv](../outputs_week45/rate_evaluation.csv).

## Phạm vi kết luận

Part 2 đã nối original MPE, oracle SuMPE, estimated/heuristic acceptance,
calibrated rate thresholds, checkpoint gating và allocation comparison.
Đúng một central detector, mỗi agent có input F riêng. Week 4 được bảo toàn.

Learned path giả định labeled attack/no-attack calibration độc lập và
conditional distributions không đổi. Histogram/EM chưa kiểm chứng posterior
upper bound/tightness ở từng x; Theorem 3.2 không tự áp dụng cho nó.
Oracle dùng true rate nên không phải detector học unknown rate. Các
threshold FPR constraints là empirical; chưa có confidence guarantee.
NSW eligibility extension và synthetic future-based predictions giữ
giả định cũ, không được tuyên bố có bảo đảm mới từ paper MPE.

Chưa chạy các attacks ngoài Byzantine, chưa stress-test nhiều seed hoặc
distribution shift, chưa có calibrated EM-only gate. Xem
[README](../README.md) để chạy lại hoặc thay quy mô nghiên cứu tiếp theo.
