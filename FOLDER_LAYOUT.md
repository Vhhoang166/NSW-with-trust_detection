# NSW project folder layout

The project is organized by week. Each week has the same three folders:

```text
NSW-with-trust_detection/
├── old week/
│   ├── code/
│   ├── document/
│   └── visualization/
├── week 1/
│   ├── code/
│   ├── document/
│   └── visualization/
├── week 2/
│   ├── code/
│   ├── document/
│   └── visualization/
├── week 3/
│   ├── code/
│   ├── document/
│   └── visualization/
├── week 4/
│   ├── code/
│   ├── document/
│   └── visualization/
├── week 4.5/
│   ├── code/
│   ├── document/
│   └── visualization/
└── week 5/
    ├── code/
    ├── document/
    └── visualization/
```

- **code:** Python programs, tests, requirements, and existing virtual environments.
- **document:** reports, explanations, guides, and historical audit records.
- **visualization:** figures, tables, and the experiment data used to produce them.
  Complete experiment-output folders stay together so figures and source data
  remain associated.

## Latest work

- [Week 5 report](week%205/document/Week5_Attack_Rate_Estimation_Report.html)
- [Week 5 guide](week%205/document/README.md)
- [Week 5 code](week%205/code/README.md)
- [Week 5 uncertainty and assumptions](week%205/document/UNCERTAINTY_AND_ASSUMPTIONS.md)
- [Week 4.5 guide](week%204.5/document/README.md)
- [Week 4 guide](week%204/document/README.md)

Run programs from a week's `code` directory. Default output paths point to that
week's `visualization` directory. Week 5's HTML report is in `document`, while
its standalone SVG/PNG figures and CSV tables are in `visualization`.

Existing numerical results, plots, PDFs, Word files, metadata, and execution
logs were moved without recomputation. Historical metadata and audit records
retain the paths and source hashes from their original runs. The exact
before/after hashes for path-only code/document changes are recorded in
`FOLDER_MIGRATION.json`; a backup of those original text files is kept under
`old week/document/layout_migration_backup.zip`.

The archived `NSW_Moradi_Final.py` is preserved byte-for-byte. No full experiment
was rerun for this reorganization. The sibling `Paper` and `Mixture Proportion`
folders were not moved or changed.
