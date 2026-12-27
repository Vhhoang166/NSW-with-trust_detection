# Week 4.5 — Central detector, SuMPE và EM-only

## Cấu trúc folder sau sắp xếp 2026-10-13

- `week 4.5/code/`: source, requirements, tests/fixtures, vendor nếu có và môi trường `.venv`.
- `week 4.5/visualization/`: các runs đã lưu, CSV, figures, calibration và metadata.
- `week 4.5/document/`: hướng dẫn này; reports, provenance và logs trong `audit/`.

Các lệnh bên dưới chạy từ **`week 4.5/code`**. Runner/validator/diagnostic
mặc định tìm output theo vị trí source, không theo working directory.
`--output-dir` tường minh vẫn giữ nghĩa đường dẫn do người dùng cung cấp;
nên dùng các đường dẫn đã ghi bên dưới để output nằm đúng folder.
Source/tests chạy độc lập với các tuần khác. Khi copy riêng code của tuần,
default output sẽ nằm trong `week 4.5/visualization/` cạnh folder code được copy.
Metadata và logs cũ giữ nguyên đường dẫn/hashes lịch sử của thời điểm chạy.

Cập nhật 2026-10-10: source/tests trong `week 4.5/code` chạy độc lập; source hashes và regression fixtures
đều local. Chỉ Byzantine, 10 legitimate/4 malicious. Chín functions/classes
valuation, attacker và allocation giữ nguyên theo fixture Week 4.5 trước
revision. Không cần source các tuần trước. Kết quả mới ở
[audit/REVISION_REPORT.md](audit/REVISION_REPORT.md).
`outputs_week45/` và `audit/VALIDATION_REPORT.md` là kết quả lịch sử trước
revision; không dùng thresholds cũ để mô tả policy mới.

## Input và convention

Mỗi agent có raw history riêng F_j, một observation mỗi round kể cả khi
excluded; beta[j] = sum(observations[j]). Không pool agents hoặc dùng beta
làm MPE input. Reference H no-attack được xác nhận, sinh độc lập.

```text
F_j = (1-p_j) H + p_j G
TIcE: H target=0, F_j target=1
kappa_H = 1 - alpha_negative
original attack rate = 1 - kappa_H
SuMPE attack rate = 1 - c_hat * kappa_retained
c_hat = len(F_retained) / len(F_original)
```

`trust_mpe.py` gọi function modules trong `vendor/sumpe/`, không import
programs `experiments_*`. H, raw histories và beta giữ nguyên. Adapter yêu
cầu >=30 samples mỗi input, kể cả retained F; đây là lựa chọn kỹ thuật,
không phải threshold do paper quy định. MIT notice ở
`vendor/sumpe/DEDPUL-MIT.txt`, provenance gốc ở `audit/source_provenance.json`.
Simulator dùng attack flag để sinh observation; inference chỉ nhận raw F,
reference/model, không nhận flag, identity hoặc true prior. Truth chỉ join
trong evaluation. `sumpe_oracle` là benchmark riêng có khai báo dùng true prior.

## Calibration và acceptance

No-attack của legitimate/malicious cùng Gaussian(.63,.14) clipped vào [0,1];
attack Gaussian(.52,.14), cũng clipped. Learned SuMPE và EM-only dùng thêm
labeled H/G, giả định conditional laws giữ nguyên khi evaluation. Labeled G
mạnh hơn H-only MPE; cải thiện so với original MPE không chỉ do subsampling.

| Dữ liệu | Stream | Vai trò |
|---|---:|---|
| Reference H | 41 | TIcE reference |
| Labeled H/G | 42/43 | Fit conditional histogram |
| Primary threshold histories | 51 | Chọn primary thresholds |
| EM fallback threshold histories | 52 | Chọn fallback threshold riêng |
| Rate evaluation | 61 | Independent benchmark |
| NSW observations | 2, seeds 42/55/68 | Allocation evaluation |

Streams dùng SeedSequence. Default calibration: 4,000 samples/nhóm, seed
2026045. Model/reference hashes được lưu. Histogram có 32 interior bins,
hai endpoint atom bins, smoothing .5. EM fit target prior riêng từ raw F rồi
tính prior-adjusted no-attack posterior. EM-only dùng chính prior, không TIcE
hoặc rejection. Observation x không phải acceptance probability. Oracle
posterior dùng density trong (0,1) và atom masses ở 0/1.

Identifiability dùng empirical CDF distance D của **bin index thực sự dùng
bởi EM**, so với sampling uncertainty:

```text
eps_H + eps_G = sqrt(log(4/alpha)/(2*n_H)) + sqrt(log(4/alpha)/(2*n_G))
alpha = .01
```

Hai one-sample DKW bounds cộng union bound áp dụng cả discrete laws có atoms;
xem [Wei–Dudley, DKW inequalities](https://arxiv.org/abs/1107.5356). Nếu D
không vượt uncertainty, trả `insufficient_separation`, rate=None, không có
fallback. Artifact ghi D/uncertainty/lower bound; L1 chỉ còn diagnostic.
Calibration nhỏ có thể abstain. Vượt bound không chứng nhận pointwise
posterior hoặc distribution shift. Learned posterior chưa có certified
upper bound; không gán bảo đảm Theorem 3.2/Corollary 3.3 cho learned path.
EM fallback là policy simulation bổ sung, không phải SuMPE estimate.

## Checkpoints, thresholds và failures

Default warm-up 200, checkpoint mỗi 50 rounds. Calibration dùng toàn schedule
của lượt chạy, rates 0/.1/.2/.3/.75/.95/1, 8 histories/rate. Positive là
`p > acceptable_true_rate` (default .2), khác malicious identity tại p=.1.
Chọn tau .05–.95 bước .01 để tối đa checkpoint TPR, với empirical **ever-flag
FPR** <= .05 trên negative histories; tie-break ever FPR, checkpoint FPR,
rồi tau. Fallback tau chọn trước trên stream 52 và đóng băng; primary policy
calibration stream 51 tính cả fallback/held decisions. Evaluation không chọn
tau. Decision strict `rate > tau`. Đọc thresholds của đúng output profile.

Constraint là empirical, không bảo đảm population/horizon FPR. Số negative
histories và descriptive binomial upper bound được ghi; bound sau threshold
selection không phải chứng nhận FPR.

| Checkpoint | Primary rate | Decision |
|---|---|---|
| Success | Estimate mới | Primary tau |
| Learned SuMPE giữ 0 hoặc <30 samples | None, giữ failure | EM prior với fallback tau riêng |
| Failure khác | None | Giữ effective state hợp lệ gần nhất |
| H/G không đủ separation | None | Không có estimate/fallback mới |

Fallback ghi `em_only_fallback`, `decision_status=fallback_em`. Không redraw,
không acceptance floor, không biến failure thành SuMPE rate=1. Nếu EM fit
prior=1, số 1 chỉ ở fallback/effective fields. Không tau thì không tự fallback.
Recovery dùng lại primary tau. Primary/effective rate, method, tau và estimate
round lưu riêng; failures sau fallback giữ đúng effective state. Chưa có
estimate đầu tiên thì rate gate chưa flag. Histories tiếp tục trong warm-up.

## Modes và comparison

| Mode | Gate |
|---|---|
| `none` | Không exclude |
| `detector` | Central beta-gap baseline |
| `original_mpe` | H-only TIcE |
| `sumpe_estimated` | Learned SuMPE, explicit low-retention EM fallback |
| `em_only` | Labeled H/G + EM, threshold riêng |
| `oracle` | Identity oracle, allocation control |
| `sumpe_oracle` | Optional true-prior benchmark |
| `truthful` | Optional truthful-reports control |

Six primary modes là none/detector/original_mpe/sumpe_estimated/em_only/oracle.
End-to-end giữ cumulative/identity oracle gate từ đầu, rate gates từ warm-up.
`--matched-warmup-comparison` chạy thêm cùng profile với mọi exclusion gate,
kể cả identity oracle, chỉ bắt đầu tại warm-up. Detector vẫn update trước đó.
Observations/valuations/allocation algorithm giữ nguyên. Matched identity
oracle là latency control, khác oracle hoạt động từ round 1.

Independent rate benchmark: rates 0/.1/.2/.25/.5/.75/.95/1, cùng schedule.
Primary MAE conditional on success phải đọc cùng coverage; effective-decision
MAE/FPR/DR gồm fallback/held decisions, failures không bỏ khỏi denominators.
`case_summary.csv` phân tách từng rate/size.

## Chạy lại

Đã kiểm tra Python 3.13.2, NumPy 2.3.4, SciPy 1.16.3, Matplotlib 3.10.7,
bitarray 3.11.0; requirements và lock file local.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v

# Revision: 36 NSW runs, mỗi run 300 rounds
.venv/bin/python NSW_FrankWolfe_experiment.py --rounds 300 --trials 3 \
  --calibration-trials 8 --rate-benchmark-trials 20 \
  --matched-warmup-comparison --output-dir "../../week 4.5/visualization/outputs_revision_checks"
.venv/bin/python revision_diagnostics.py --output-dir "../../week 4.5/visualization/outputs_revision_checks"
.venv/bin/python validate_outputs.py "../../week 4.5/visualization/outputs_revision_checks"
.venv/bin/python validate_outputs.py "../../week 4.5/visualization/outputs_revision_checks/matched_warmup"

.venv/bin/python NSW_FrankWolfe_experiment.py --quick --output-dir "../../week 4.5/visualization/outputs_smoke"
.venv/bin/python NSW_FrankWolfe_experiment.py --figures-only --output-dir "../../week 4.5/visualization/outputs_revision_checks"
.venv/bin/python NSW_FrankWolfe_experiment.py --rate-benchmark-only --output-dir "../../week 4.5/visualization/outputs_rates_only"
```

Runner default: 500 rounds, 3 trials, output `week 4.5/visualization/outputs_week45` từ root dự án. Dùng output-dir
mới để giữ lịch sử. Figures-only không chạy lại simulation/calibration hoặc
expectation. `revision_diagnostics.py` riêng chạy H=G và expectation, mặc định
1,000 histories. Quick thresholds chỉ dành cho smoke. `--base-attack-prob`,
`--acceptable-true-rate` và checkpoint options được ghi metadata.

## Outputs và audit

- `observations.csv`: raw observations/beta, không truth.
- `ground_truth.csv`: flags, probabilities, realized fractions; chỉ evaluation.
- `agent_trace.csv`: beta/gap, primary/effective rates, method/tau, flag,
  exclusion và allocation.
- `rate_checkpoints.csv`: full mode/trial/agent/checkpoint grid, primary/fallback/
  held state, retention/correction/status; không truth. Schema version 2.
- `rate_evaluation.csv`: truth join, cả rate-positive và identity labels.
- `trial_summary.csv`, `online_progress.csv`, `paired_comparison.csv`: NSW,
  cumulative legitimate false exclusions và rate-negative exclusion counts.
- `calibration/`, `rate_benchmark/`: frozen calibration, independent probes,
  negative-exposure tables theo checkpoint (gồm p=.1/.2).
- `expected_beta.csv`, histogram và figures 12/13: means sau clipping,
  E[beta_M,T] = T[(1-p)E_L+pE_M].
- `latency_comparison.csv`, figure 14: end-to-end và matched warm-up.

Validator bắt buộc checkpoint file nếu metadata có rate modes; reject missing
file/row/mode, duplicate hoặc sai schedule. Replay primary/effective states
qua success/fallback/failure và đối chiếu **mọi round** trace; kiểm tra beta
sums, paired observations, budgets, zero allocation cho excluded agents.
Tests dùng frozen local fixture, canonical JSON AST hashes đối chiếu Python
3.12/3.13. Full scientific suite chạy Python 3.13.

CI dùng sample SD ddof=1 và Student-t 95% pointwise intervals, ghi n; n=1
chỉ observed value, không CI. Không coi là simultaneous confidence band.
61 tests và standalone smoke pass; hai 18-run comparisons pass strict
validator. Revision chưa cho thấy SuMPE vượt EM-only: hai gate cùng NSW ở
3 trials, EM-only có effective rate MAE thấp hơn. High-rate fallback sửa
coverage quyết định trong probes, primary SuMPE vẫn có low-retention failures.
