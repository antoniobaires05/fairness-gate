# Results website

A single static page that explains the project and charts the latest build:
- **The 8 gates**: 2 gated metrics × 4 attributes as pass/fail tiles per model, with value, limit, 95% CI and the two groups behind each gap
- **Data**: the row funnel
- **Models**: Models 1–3 (baseline and two alternatives); Model 1's text follows the algorithm in `ml/model_config.yaml`. The page uses reader-facing names; code and data keep `vendor_*` and champion/challenger.
- **How the model learns**: two real test applicants walked through predict → compare (log-loss) → update → repeat, plus a checklist of what makes the supervised setup correct
- **Training**: learning curves, boosting loss, feature importance
- **Evaluation**: ROC, gated gaps with 95% CIs, per-group error rates
- **Inference**: score distributions, cut-off sweep, before/after mitigation

- `web/build.py` builds it with pandas + Plotly from the reports the gate already wrote
  (`ml/reports/hmda/`). If `data/raw/hmda/hmda_2024_DE.csv` is present it re-fits the
  models on the same seeded split for the training charts; otherwise it skips them.
- `web/template.html` holds the page text and styling. Edit wording there; numbers and
  charts are filled in at build time.
- Output: `web/dist/index.html` (gitignored), one file, about 0.4 MB. Plotly.js loads from jsDelivr.

## Build locally (PowerShell)

```powershell
.\.venv\Scripts\activate
pip install -r web\requirements.txt          # first time only
python -m ml.compare --dataset hmda           # refresh the reports (exit 1 is the gate failing, expected)
python -m web.build
start web\dist\index.html
```

## Publish on GitHub Pages

CI builds the page on every run and deploys it from `main` (the `publish` job in
`.github/workflows/fairness-gate.yml`). One-time setup:

1. GitHub repo > **Settings > Pages > Build and deployment > Source: GitHub Actions**.
   Pages on a private repo needs GitHub Pro (free with the Student Developer Pack);
   otherwise make the repo public.
2. Push to `main`. The page appears at `https://<user>.github.io/<repo>/`.

**Custom domain (optional):** in **Settings > Pages > Custom domain**, enter the
domain, then at your DNS provider add a `CNAME` record pointing `www` (or a
subdomain) to `<user>.github.io`. Tick **Enforce HTTPS** once the certificate is issued.
