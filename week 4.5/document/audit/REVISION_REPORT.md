# Week 4.5 revision — 2026-10-10

Revision đã cập nhật trực tiếp folder Week 4.5. EM-only được thêm thành
baseline đầy đủ; low-retention SuMPE dùng một EM decision fallback được
calibrate riêng, giữ nguyên primary failure/rate=None. Validator kiểm tra
full checkpoint grid và held state ở mọi round. H=G control abstain. Folder
đã chạy độc lập, không cần source tuần trước.

Đây là validation ngắn, không phải rerun đầy đủ profile 500 rounds cũ.
Kết quả mới nằm trong `outputs_revision_checks/`; kết quả lịch sử
`outputs_week45/` giữ nguyên. Source Week 4 và các ZIP không được cập nhật.

## Policy và tương ứng với paper

Convention TIcE H=0/F=1, kappa=1-alpha_negative, correction trước complement,
reference H nguyên vẹn, rejection trên F, raw history/beta giữ nguyên. Không
đặt acceptance floor, redraw hoặc gán SuMPE rate=1 khi giữ 0 samples.
Learned acceptance vẫn là histogram H/G + target-prior EM, không phải một
certified pointwise posterior upper bound. Không áp dụng bảo đảm theorem
của paper cho learned path hoặc fallback engineering policy này.

Low retention được phân biệt bằng `no_retained_samples` và
`insufficient_retained_samples` (<30); primary attack_rate_estimate luôn
None. Nếu EM fit thành công và đã có frozen fallback tau, gate dùng
`em_only_fallback`. Threshold này chọn trên stream 52, khác primary threshold
histories stream 51 và evaluation stream 61. Generic failures giữ latest
valid effective decision, kể cả decision từ fallback; recovery trở lại
primary method/tau. Fields primary/effective rate, method, tau và round tách
riêng. Không tau thì không có implicit fallback. Inference không nhận truth.

## Low-retention case đã báo lỗi

Cùng agent 11, seed 68, trial 3, cùng raw observations:

| Checkpoint | Retained | Primary status | SuMPE rate | EM fallback rate | Flag |
|---:|---:|---|---|---:|---|
| 200 | 0 | no_retained_samples | None | 1.000000 | True |
| 250 | 14 | insufficient_retained_samples | None | .933418 | True |
| 300 | 29 | insufficient_retained_samples | None | .918828 | True |

Fallback tau=.33. Số 1 là EM boundary fit, không được ghi thành SuMPE estimate.
Đây là sửa decision policy; primary estimator vẫn thất bại ở cả ba checkpoints.

Independent benchmark có 20 histories mỗi rate ở checkpoints 200/250/300.
Tại checkpoint đầu 200:

| True p | SuMPE primary coverage | EM fallbacks | Learned pipeline flagged | EM-only flagged |
|---:|---:|---:|---:|---:|
| .75 | 16/20 | 4 | 20/20 | 20/20 |
| .95 | 3/20 | 17 | 20/20 | 20/20 |
| 1 | 0/20 | 20 | 20/20 | 20/20 |

Không coi 20/20 là bảo đảm mọi seed hoặc mọi distribution. Trong p=1 primary
SuMPE còn có failure cấu trúc khi acceptance giữ quá ít mẫu.

## EM-only và hiệu quả rate

Tổng 1,920 benchmark records: 8 rates × 20 histories × 3 sizes × 4 methods.
Cùng F prefixes, labeled model và schedule; thresholds từng method calibrate
riêng. Tại 300 observations, gộp 160 histories:

| Method | Primary MAE (success only) | Primary coverage | Effective MAE | Effective coverage | DR p>.2 | FPR p=0 |
|---|---:|---:|---:|---:|---:|---:|
| Original MPE | .381235 | 100% | .381235 | 100% | 57% | 15% |
| Learned SuMPE + explicit fallback | .066168 | 78.75% | .056529 | 100% | 81% | 0% |
| EM-only | .050662 | 100% | .050662 | 100% | 81% | 0% |
| Oracle SuMPE, benchmark only | .029792 | 75% | .029792 | 75% | 45% | 0% |

Oracle row thiếu estimates cho 40 histories, không có EM fallback, nên MAE
conditional nhỏ không đồng nghĩa detector tốt nhất. Learned SuMPE cũng có
34 primary failures tại size 300, tất cả dùng fallback. Không xóa failures
khỏi DR/coverage denominators. Original MPE chỉ có H, còn EM/learned SuMPE
có labeled G; đó là khác biệt thông tin cần giữ trong diễn giải.

Kết quả này **chưa cho thấy subsampling SuMPE vượt EM-only**. EM-only có MAE
thấp hơn, coverage đầy đủ và DR bằng learned pipeline trên benchmark này.
Xem `rate_benchmark/case_summary.csv`, `rate_summary.csv`, figure 9.

## Identifiability và calibration uncertainty

Thay histogram L1>.02 bằng CDF separation của histogram bin index (gồm hai
atoms), với hai one-sample DKW bounds cộng union bound, alpha=.01. Model
abstain nếu D <= eps_H+eps_G. Bin-level check tránh false identifiability
khi raw H/G khác nhau nhưng cùng nằm trong một histogram bin. Model hiện tại
có D=.295, uncertainty=.054733, lower bound=.240267.

Nguồn cho DKW: [Wei–Dudley](https://arxiv.org/abs/1107.5356). Không dùng
continuous KS p-value cho clipped atoms. Bound không chứng nhận posterior
upper bound hoặc khả năng estimate prior dưới distribution shift.

H=G probe: 20 independent calibrations × 4 true priors × 2 learned methods
=160 records. **20/20 models rejected, 0 primary rates, 0 fallback rates**,
chỉ status `insufficient_separation`. H-only MPE không có labeled G check;
không tuyên bố H-only MPE có khả năng identify true p khi H=G.

Threshold calibration 8 histories/rate ở 0/.1/.2/.3/.75/.95/1 và cả ba
checkpoint sizes. Frozen tau: original=.11, learned SuMPE=.37, EM-only=.36,
oracle SuMPE=.28, fallback=.33. Constraint là empirical ever-flag FPR<=.05
qua schedule, không chỉ FPR ở checkpoint đầu. Mỗi method có 24 negative
histories. EM-only có 0/24 false-positive histories, các methods còn lại có
1/24; descriptive upper95 lần lượt .14247 và .21120. Sau threshold selection,
các upper bounds này không phải valid post-selection population guarantee.
Original MPE có FPR p=0 ngoài mẫu 15% tại 300, minh họa giới hạn calibration.

`negative_exposure_by_history.csv` và `negative_exposure_summary.csv` trong
rate_benchmark ghi checkpoint FPR và cumulative negative agent-rounds trên
independent histories cho p=0/.1/.2. Tại p=0, size 300, original MPE có mean
7.65 false-excluded agent-rounds/history; learned/EM/oracle SuMPE là 0 trong
samples đã chạy. Zero observations of errors không chứng nhận zero risk.

## NSW: end-to-end và common gate start

300 rounds × 3 seeds × 6 modes × 2 scenarios =36 runs. Cùng observations
trong modes và giữa scenarios; hai observations.csv giống nguyên byte.
End-to-end giữ cumulative/identity oracle từ round 1, rate gates từ round
200. Matched comparison chỉ cho mọi gate exclude từ round 200, kể cả identity
oracle. Histories vẫn update đầy đủ. Mean NSW/Offline NSW:

| Mode | End-to-end | Common gate start=200 | End-to-end false legitimate agent-rounds/trial |
|---|---:|---:|---:|
| none | .497354 | .497354 | 0 |
| cumulative trust | .658582 | .547840 | 42.3333 |
| original MPE | .514055 | .514055 | 34.6667 |
| learned SuMPE + fallback | .547840 | .547840 | 0 |
| EM-only | .547840 | .547840 | 0 |
| identity oracle | .676630 | .547840 | 0 |

Matched cumulative false exclusions là 0; matched original vẫn 34.6667/trial.
Learned/EM flag cùng agents tại checkpoint đầu trong ba trials nên allocation
và NSW giống nhau. Matched cumulative/identity oracle cũng cho cùng NSW ở
profile này. Không suy ra equivalence cho mọi histories hoặc estimator rate
accuracy. Chênh lệch end-to-end gồm latency; paired comparison mới giúp đọc
riêng tác động common start. `latency_comparison.csv` và figure 14 ghi cả
Student-t CI và cumulative exposure, không chỉ final FPR.

Positive-rate metrics dùng p>.2, identity metrics dùng malicious identity.
Malicious p=.1 được tính là rate-negative; tests xác nhận hai loại metric
không bị nhập nhằng. Ground truth labels chỉ có trong evaluation joins.

## Expectation, thống kê và export validation

1,000 histories dùng actual core observation channel và Byzantine attacker;
T=300, p=.75. Conditional means sau clipping: E_L=.6298214380,
E_M=.5199925665. Malicious expected beta=164.2349353; empirical mean
164.1854713, residual -.6115 theoretical SEM. Legitimate expected
188.9464314; empirical188.9392451, residual -.0941 SEM. Figures 12/13 và CSV
cho histogram H/G/mixture, average beta cùng theoretical curve. Analytic
clipped moments còn được unit test so với numerical integration.

CI dùng sample SD ddof=1, Student-t, ghi n; n=1 không CI. Với n=3, pointwise
interval còn nhạy giả định trial outcomes; không phải simultaneous band.

Cả hai strict validators pass: mỗi scenario 18 runs, 75,600 rows mỗi agent
CSV, 378 mandatory checkpoints, mỗi agent đúng 300 observations, beta sum
error=0, max budget error=1.11e-16, excluded nonzero allocation rows=0.
Validator replay primary/fallback/held states rồi crosscheck mọi round trace.
Tests cố tình thiếu file/row, duplicate, sai schedule/tau/trace hoặc gán giả
SuMPE estimate đều bị reject. Legacy output 500 rounds cũng pass strict
schema-1 compatible validator, không sửa dữ liệu lịch sử.

61 tests pass trên Python 3.13.2. Bản standalone chỉ copy local sources,
vendor/tests/fixtures, không sibling folders: 61 tests, quick runner 250
rounds × 1 trial × 6 modes và validator đều pass. Chín canonical AST
fingerprints cũng match trên Python 3.12.11 (stdlib-only check, không tuyên bố
scientific suite đã chạy Python 3.12). Fixture numerical controls 40 rounds
none/oracle/truthful giữ nguyên.

Logs và evidence: `tests_revision.log`, `standalone_*.log`,
`standalone_folder_validation.json`, `ast_python312_validation.json`,
`revision_output_validation.json`, `matched_output_validation.json`,
`revision_validation.json`. Run metadata lưu đúng hashes của tất cả runtime
sources hiện tại; diagnostic helper và tests có hashes riêng trong audit.
