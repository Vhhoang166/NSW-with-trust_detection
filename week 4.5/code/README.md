# Week 4.5 — source và tests

Hướng dẫn đầy đủ: [week 4.5/document/README.md](../document/README.md).
Kết quả và figures: [week 4.5/visualization](../visualization).
Reports và audit logs: [week 4.5/document/audit](../document/audit).

Chạy từ folder này:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python NSW_FrankWolfe_experiment.py
.venv/bin/python validate_outputs.py
```

Runner mặc định ghi sang `week 4.5/visualization/` tại root dự án. `--output-dir`
tường minh vẫn được dùng khi cần chọn một folder khác. Tests và runtime
không đọc source của tuần khác. Các results cũ được chuyển nguyên vẹn,
không chạy lại simulation khi sắp xếp folder.
