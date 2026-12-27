# Sắp xếp week 4.5 — 2026-10-13

Source/tests/requirements giữ trong `code/week 4.5`. CSV/figures/
metadata/calibration được chuyển tới `output/week 4.5`. README đầy
đủ và audit logs/reports được chuyển tới `docs/week 4.5`.
ZIP cũ nếu có nằm trong docs/week 4.5/archives, vẫn là snapshot lịch sử.

Runner, validator và diagnostic defaults dùng `project_paths.py` local để
tìm output của đúng tuần, không phụ thuộc working directory. `--output-dir`
tường minh giữ nguyên nghĩa đường dẫn. README commands đã cập nhật.

163 files lịch sử (gồm 128 output files) khớp SHA256 trước
move. README được sửa có chủ ý để chỉ đường dẫn mới. Core simulation giữ
nguyên byte. Các metadata/logs cũ vẫn giữ provenance/hashes/đường dẫn tại
thời điểm chạy; chúng không được viết lại thành hashes của runner mới.

61 tests pass trong repo và khi copy riêng code/tests sang folder
standalone không có các tuần khác. Runner CLI smoke pass từ root dự án.
Default output validator và smoke validator pass; Week 4.5 còn kiểm tra
revision/matched outputs. Kết quả cũ không được chạy lại hoặc vẽ lại.
Evidence chi tiết: layout_validation.json, layout_move_manifest.json,
tests_after_rearrangement.log, layout_standalone_tests.log,
layout_runner_smoke.log và các layout_*validation.json.
