# Week 4 standalone, statistics and expectation verification

Ngày sửa/kiểm tra: 2026-10-10. Chỉ đọc source Week 4/Week 4.5;
không đọc hoặc import source Week 3. Báo cáo này cập nhật phần dependency,
CI và expectation; các báo cáo trước trong audit là lịch sử.

## Core và standalone

Core `NSW_FrankWolfe.py` giữ nguyên byte-for-byte, SHA-256:
`75c3e35a17d8c237a6c98f1b43ecb3757fb78e1a14ec50e791ef17d06008eafe`.
Valuations, attackers, allocation, trust channel và cumulative gap threshold
không thay đổi. Runner hash local source, không cần sibling folders.
Regression tests dùng frozen current Week 4 fixture, không claim một lần
so sánh mới với source các tuần trước.

29 tests pass trong môi trường riêng Week 4, bao gồm các 20 core contracts,
5 tests CI/migration và 4 tests clipped expectation. Log: tests_standalone.log.
Một quick run mới hoàn tất CSV → metadata → toàn bộ figures với n=1,
CI columns trống, không vẽ error bars. Log: standalone_smoke.log.
Kiểm tra ZIP giải nén độc lập được ghi riêng ở standalone_package_validation.json.

## Student-t intervals

Mean ± t(0.975,n-1) × sample SD(ddof=1)/sqrt(n). Figures ghi rõ n.
Single trial chỉ là observed value, không có CI. Intervals là pointwise,
exact under normal independent trial outcomes, otherwise approximate.
Không thay đổi các raw simulation CSV hoặc mean đã lưu; hashes trước/sau
và intervals đã đối chiếu lại trực tiếp với trial_summary.csv trong
statistics_refresh_validation.json.

Week 4, n=10: cumulative-trust final mean NSW ratio 0.6727979936;
Student-t half-width 0.0025092757.
Week 4.5, n=3: cumulative-trust half-width 0.0168883353;
estimated SuMPE half-width 0.0329401221. Mean NSW giữ nguyên.
Legacy progress CI exports có bản sao lưu, refresh là idempotent.
Các source hashes của lượt chạy cũ được giữ để không thay đổi provenance.

## Expectation và observation distributions

Diagnostic dùng actual core generator và constant-probability Byzantine
attacker, 1.000 independent histories × 2.000 rounds, hai subjects mỗi
history (legitimate và malicious). Đây là observation-only model check;
không thêm NSW allocation trials hoặc dùng labels cho detector.

Conditional clipped means:
E_L = 0.6298214380321923; E_M = 0.5199925665207842.
Mixture p=0.75 cho mean 0.5474497843986361.
Theoretical E[beta_M(2000)] = 1094.8995687972722.
Empirical mean = 1094.7707043315568; theoretical SEM = 0.20887216691362248;
residual = -0.6169537455352516 SEM. Legitimate residual = -0.6459270695 SEM.
Realized diagnostic attack fraction = 0.750188.

Analytical clipped moments được đối chiếu bằng independent numerical
integration. Test gọi actual core observation generator 36.000 lần và
kiểm tra accumulated beta expectation trong 5 theoretical standard errors
với fixed seed. Đây là Monte Carlo sanity check, không chứng minh guarantee
cho mọi sample. Figures 9/10, raw bin counts, per-round means và JSON
validation nằm trong outputs_central_byzantine.

## Cumulative cost và CSV invariants

40 original NSW runs × 2.000 rounds đã được audit lại độc lập.
Mỗi bảng observations/ground_truth/agent_trace có 1.120.000 dòng;
mỗi agent có đúng 2.000 observations, beta sum error 0;
maximum round-budget error 1.11e-16; excluded nonzero allocation rows 0;
không có ground truth columns trong observation input.

Final FPR=0 không xóa chi phí đầu kỳ: cumulative false exclusions trung bình
**56.1 legitimate agent-rounds/trial**. Figure 11 và trial/progress CSVs
hiển thị chi phí này. Threshold vẫn giữ nguyên để làm baseline.
