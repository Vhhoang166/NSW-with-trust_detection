# Week 4 — Part 1: một central cumulative-trust detector

## Cấu trúc folder sau sắp xếp 2026-10-13

- `week 4/code/`: source, requirements, tests/fixtures, vendor nếu có và môi trường `.venv`.
- `week 4/visualization/`: các runs đã lưu, CSV, figures, calibration và metadata.
- `week 4/document/`: hướng dẫn này; reports, provenance và logs trong `audit/`.

Các lệnh bên dưới chạy từ **`week 4/code`**. Runner/validator/diagnostic
mặc định tìm output theo vị trí source, không theo working directory.
`--output-dir` tường minh vẫn giữ nghĩa đường dẫn do người dùng cung cấp;
nên dùng các đường dẫn đã ghi bên dưới để output nằm đúng folder.
Source/tests chạy độc lập với các tuần khác. Khi copy riêng code của tuần,
default output sẽ nằm trong `week 4/visualization/` cạnh folder code được copy.
Metadata và logs cũ giữ nguyên đường dẫn/hashes lịch sử của thời điểm chạy.

Bản Week 4 chạy độc lập: source, requirements và test fixtures đều nằm
trong `week 4/code`; không cần folder tuần trước. Lần sửa này chỉ đọc Week 4/Week 4.5, giữ nguyên toàn bộ core Week 4.
Mốc Part 1 đã hoàn tất: một detector trung tâm, đúng một observation mỗi
agent mỗi round, cumulative-trust gate, CSV và figures, kiểm tra ngân sách
và allocation bằng 0 cho agents bị excluded.

## Setup giữ nguyên

- 10 legitimate, 4 malicious; chỉ chạy Byzantine với xác suất tấn công
  không đổi `base_attack_prob=0.75` cho mỗi malicious agent.
- Valuations: lognormal(mean=0, sigma=0.8), chia `valuation_scale=14`.
- Predictions, distortion của Byzantine, set-aside/greedy allocation
  (`allocation_alpha=0.5`) và offline Frank-Wolfe giữ nguyên code Week 3.
- Budget mỗi round là 1; nếu không có eligible agent, giữ toàn bộ budget.
- Mặc định 2.000 round, 10 trial, seed `42 + 13*(trial-1)`.
- Bốn control: `none`, `detector`, `oracle`, `truthful`. Chỉ `detector`
  dùng flags của central detector để gate. Oracle dùng malicious identities
  để đánh giá; truthful không tấn công và không gate.

Burst, Poison, Mimicry và Compound để bước sau. Các định nghĩa attacker
được giữ để tiện tiếp tục, nhưng config/CLI Part 1 chỉ chấp nhận Byzantine.
SuMPE chưa được tích hợp vào baseline này.

## Detector và observation

`NSWTrustworthySim.detector` là một `CentralTrustDetector` duy nhất;
detector không thuộc tập agents và không nhận allocation. Nó giữ:

| State | Nội dung |
|---|---|
| `beta[j]` | Tổng raw trust observations của agent j |
| `observations[j]` | Toàn bộ observations, kể cả sau khi bị excluded |
| `attack_rate_estimates[j]` | `None`, chờ estimator trong phần tiếp theo |
| `flagged_agents` | Tập agents có gap vượt threshold hiện tại |

Simulator quyết định attack/no attack, rồi generator sinh một observation
cho mỗi agent. Distribution được giữ từ Week 3: Gaussian được clip vào
[0,1], mean 0.63 cho legitimate/no attack, mean 0.52 khi malicious attack,
standard deviation 0.14. **Chỉ simulator/generator biết attack flag**.
`CentralTrustDetector.update_round(observations)` nhận vector dài 14,
không nhận ground truth, malicious identities hay true probabilities.

Sau round k:

```text
beta[j] = sum(observations[j])
gap[j] = max(beta.values()) - beta[j]
xi(k) = 0.25 * sqrt(1.10 * k * log(k+1))
flagged[j] = gap[j] > xi(k)
```

Ngưỡng giữ nguyên từ Week 3; method `threshold(t)` dùng t zero-based,
t=k−1. Flags được tính lại mỗi round, nên agent có thể được unflag nếu
gap giảm xuống dưới ngưỡng. Không còn self-observation exception,
`majority_vote`, `votes_post` hoặc `votes_required`. Attacker đọc gap
trực tiếp từ central detector; Byzantine vẫn dùng xác suất không đổi.

## Chạy

Python 3.13.2, NumPy 2.3.4, SciPy 1.16.3 và Matplotlib 3.10.7 đã được dùng để kiểm tra
trên máy này. Nếu cần môi trường riêng, chạy từ thư mục `week 4/code`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python NSW_FrankWolfe_experiment.py --quick --output-dir "../../week 4/visualization/outputs_smoke"
.venv/bin/python NSW_FrankWolfe_experiment.py
```

Runner mặc định ghi vào `week 4/visualization/outputs_central_byzantine/` từ root dự án.
Có thể dùng `python3` trực tiếp khi môi trường đã có dependencies.
Lượt chạy mặc định với toàn bộ 10 trial và 4 control **đã hoàn tất**.

```bash
python3 NSW_FrankWolfe_experiment.py --modes detector --rounds 2000 --trials 10 --output-dir "../../week 4/visualization/outputs_detector_only"
python3 NSW_FrankWolfe_experiment.py --figures-only --skip-expectation-check
python3 -m unittest discover -s tests -v
python3 validate_outputs.py "../../week 4/visualization/outputs_central_byzantine"
```

`--figure-seed` và `--figure-agent` chọn trace cho figures 6/8; mặc định
seed 42 và agent 10 (malicious agent đầu tiên trong setup này).

## Outputs

| File | Nội dung |
|---|---|
| `observations.csv` | `trial, seed, round, agent_id, trust_observation, cumulative_trust`, thêm attack type/gate mode để phân biệt runs; không có ground truth |
| `ground_truth.csv` | Evaluation riêng: `is_malicious, attacking, true_attack_probability, realized_attack_fraction`, true valuation và true greedy utility |
| `agent_trace.csv` | β, gap trước/sau observation, threshold, flag/exclusion, allocation và reported state cho mọi agent |
| `trial_summary.csv` | Kết quả từng trial/control và số observations |
| `online_progress.csv` | Mean/CI qua trials theo round |
| `paired_comparison.csv` | So sánh paired controls khi chạy đủ bốn modes |
| `run_metadata.json` | Week/Part, configs, seeds, thời gian, source SHA-256 và completion state |

Ground truth dùng cho scoring và plots đánh giá, không được truyền vào
detector. `realized_attack_fraction` là số lần attack tính đến round k
chia k; true probability là 0.75 cho malicious Byzantine, 0 cho legitimate.
Trong control truthful, cả true probability và realized fraction đều 0.
Không gán các giá trị ground truth này vào `attack_rate_estimates`.

Figures giữ so sánh NSW, malicious allocation, detection/false positives,
milestones và utility. Figure 6 thay votes bằng cumulative β, maximum β,
gap và threshold. Figures 6/8 chạy được với Byzantine riêng, không cần
trace Mimicry. Để chỉ vẽ lại kết quả đã lưu, dùng
`--figures-only --skip-expectation-check`. Nếu không có flag skip,
`--figures-only` vẫn chạy expectation diagnostic mặc định 1.000 histories.

## Kiểm tra đã hoàn tất

Xem [audit/AST_COMPATIBILITY_REPORT.md](audit/AST_COMPATIBILITY_REPORT.md),
[audit/tests_python313_ast_fix.log](audit/tests_python313_ast_fix.log),
[audit/STANDALONE_STATISTICS_REPORT.md](audit/STANDALONE_STATISTICS_REPORT.md) và
[audit/full_output_validation_standalone.json](audit/full_output_validation_standalone.json).
Báo cáo/log cũ trong `audit` là lịch sử của lượt chạy trước lần sửa này.

- 33 tests đạt trên Python 3.13: observation count/sum, inference replay chỉ từ observations,
  budget/exclusion, paired RNGs, ground truth logging, default configs,
  regression bằng fixture Week 4 đóng gói sẵn và kiểm tra CSV export.
- 4 AST tests đạt trên Python 3.12, gồm kiểm tra cả chín frozen hashes.
- Đủ 40 runs × 2.000 rounds; mỗi agent có đúng 2.000 observations.
- 1.120.000 dòng trong **mỗi** bảng observations/ground truth/agent trace.
- Kiểm tra độc lập toàn bộ CSV: đúng tổng β, gap/flag, budget, prefix attack
  fraction, và không có allocation dương cho agents bị excluded.

Threshold chưa được retune: nó có false exclusions ở một số round đầu.
Đây là baseline để đánh giá tác động đổi detector và so sánh estimator sau.
Các CI/metrics phản ánh 10 seeds đã chạy, không phải bảo đảm cho mọi seed.

## Metadata và regression độc lập

Runner bắt buộc hash các source đang chạy trong **folder hiện tại**; không
truy cập source tuần trước. Hash cũ đã lưu trong metadata của các kết quả
cũ vẫn là provenance lịch sử, không phải dependency.
`tests/fixtures/week4_baseline.json` chốt defaults, AST hashes và các
control none/oracle/truthful 40 rounds từ core Week 4 trước lần sửa này.
Tests không tự sinh lại fixture và không đọc source ngoài package.
AST được serialize thành canonical JSON trước khi hash; không phụ thuộc
format `ast.dump()` giữa Python 3.12/3.13. Empty optional fields/lists được
chuẩn hóa, nhưng thay đổi node/operator/literal vẫn làm hash thay đổi.

## Mean và confidence intervals

Error bar cho mean qua n independent trials dùng:

```text
half_width = t.ppf(0.975, df=n-1) * std(values, ddof=1) / sqrt(n)
```

Figures ghi rõ n. Đây là **pointwise Student-t intervals**, chính xác khi
trial outcomes độc lập và normal; ngoài trường hợp đó là xấp xỉ, không
phải simultaneous confidence band hoặc bảo đảm cho mọi seed. Với n=1,
CSV để trống CI và figures chỉ hiển thị observed value, không vẽ error bar.
Rate bands được giới hạn [0,1] khi hiển thị; cột CI lưu half-width gốc.

`--figures-only` chuyển các legacy CI đã biết (population SD × 1.96) sang
Student-t đúng một lần, bằng biến đổi đại số; giữ nguyên các chuỗi mean.
Bản trước chuyển đổi lưu ở `online_progress_legacy_population_ci.csv`.
`run_metadata.json` ghi convention mới và lần refresh, giữ source hashes
lịch sử. Các raw simulation CSV và mean NSW không đổi.

## Kiểm chứng expectation sau clipping

Runner tự thêm figures 9/10 và dữ liệu diagnostic. Có thể chạy riêng:

```bash
python3 expectation_check.py --rounds 2000 --trials 1000
python3 NSW_FrankWolfe_experiment.py --figures-only --expectation-trials 1000
```

`--quick` dùng 20 diagnostic histories; `--skip-expectation-check` bỏ qua
phần diagnostic. Số histories này tách khỏi số NSW performance trials.
Diagnostic gọi trực tiếp `_trust_observation` và Byzantine attacker của
core, không chạy allocation và không đưa ground truth vào detector.

Với X ~ N(mu,sigma²), a=-mu/sigma, b=(1-mu)/sigma:

```text
E[clip(X,0,1)] = mu*(Phi(b)-Phi(a)) + sigma*(phi(a)-phi(b)) + 1-Phi(b)
E[beta_M(T)]   = T*((1-p)*E_L + p*E_M)
```

E_L là conditional mean của malicious no-attack sau clipping; E_M là
conditional mean khi attack sau clipping. Legitimate mean được tính riêng
để vẫn đúng khi config thay đổi distribution của legitimate agents.
Setup hiện tại cho E_L=0.6298214380, E_M=0.5199925665, p=0.75.
T=2000 cho theoretical beta_M=1094.8995688; average qua 1.000 histories
là 1094.7707043 (chênh -0.617 theoretical standard errors).

- `09_observation_histograms.png`: no attack, attack, mixture; dữ liệu bin
  counts ở `observation_histogram.csv`.
- `10_expected_beta.png`: empirical average beta và theoretical expected
  beta; dữ liệu ở `expected_beta.csv`, checks ở `expectation_validation.json`.
- `11_cumulative_false_exclusions.png`: cumulative legitimate agent-rounds
  excluded; không chỉ dựa vào final FPR.

Baseline threshold giữ nguyên. Qua 10 NSW trials, detector có final FPR=0
nhưng **56.1 legitimate agent-rounds/trial** bị excluded trước đó. Đây là
chi phí cumulative phải báo cáo khi so sánh detector ở các bước tiếp theo.
