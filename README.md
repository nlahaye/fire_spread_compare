# fire_spread_compare

## Case reports (animation, tables, summaries)

`case_report.py` builds an animation, figures, CSV/Markdown tables and a paste-ready `summary.md` for one simulation case. It compares the simulation with FEDS and SAFD (VIIRS) fire fronts over reference RGB imagery and also checks SAFD against FEDS. With a `models:` block, it also intercompares Pyretechnics, ELMFIRE and CAWFE against the observations and against each other.

```bash
pip install -r requirements_case_report.txt
python case_report.py run -y configs/case_report/glass_case_report.yaml configs/case_report/creek_case_report.yaml
python case_report.py aggregate -i case_reports/glass case_reports/creek -o case_reports/all_cases
```

See [docs/case_report.md](docs/case_report.md).
