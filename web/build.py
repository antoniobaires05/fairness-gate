"""Build the public results page: one static, scrollable HTML file with interactive charts.

Usage:
    python -m web.build [--dataset hmda] [--out web/dist]

Reads what the gate already wrote (ml/reports/<dataset>/: comparison.json, each model's
predictions.csv and fairness_report.json) for the evaluation and inference charts. If
the raw data is present, it also re-fits the models on the same seeded split to chart
training (learning curves, boosting loss, feature importance); without it those charts
are skipped. Writes <out>/index.html, ready for GitHub Pages or any static host.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

from ml import ingest, train
from ml.compare import THRESHOLDS_PATH, load_policy
from ml.config import ALGORITHMS, load_model_config
from ml.ingest_hmda import FEATURE_CATALOG, clean, load_raw
from ml.models import SEED, build_model

WEB_DIR = Path(__file__).resolve().parent
TEMPLATE = WEB_DIR / "template.html"

# Categorical slots 1-4 of the validated reference palette (light mode); the page
# swaps in the dark-mode steps at render time (see template.html, DARK_SWAP).
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

# Filled by _register_models() from comparison.json: Vendor A's report name depends on the
# algorithm in ml/model_config.yaml (vendor_a_logreg, vendor_a_rf, ...). Color follows
# the vendor, so Vendor A keeps slot 1 whatever its algorithm.
VENDOR_A = "vendor_a_logreg"
MODEL_ORDER: list[str] = []
MODEL_COLOR: dict[str, str] = {}
MODEL_LABEL: dict[str, str] = {}

# How Vendor A learns, by algorithm (shown on the model card and in the learning loop).
ALGO_MATH = {
    "logreg": "A weighted sum of features pushed through a sigmoid: P(approve) = "
              "1 / (1 + e<sup>−(w·x + b)</sup>). Weights fit by maximum likelihood "
              "(minimizing log-loss). Approve when P ≥ 0.5.",
    "rf": "Hundreds of decision trees, each grown on a bootstrap sample of applicants by "
          "choosing the splits that best separate approvals from denials. P(approve) is "
          "the share of trees that vote approve; approve when P ≥ 0.5.",
}
ALGO_UPDATE = {
    "logreg": "Each weight moves against its share of the error: "
              "w ← w − η·(p − y)·x. A confident right answer barely moves the weights; a "
              "confident wrong one moves them a lot. (scikit-learn's L-BFGS solver takes "
              "these steps using all training rows at once rather than one at a time.)",
    "rf": "A random forest does not nudge weights. Each tree is grown greedily: at every "
          "split it picks the feature and cut-off that best separate the approved from the "
          "denied training applicants, so mistakes like this one shape where trees split.",
}


def _register_models(comparison: dict) -> None:
    """Report names in comparison order (champion first), with stable colors and labels."""
    global VENDOR_A
    names = [m["model"] for m in comparison["models"]]
    VENDOR_A = next(n for n in names if n.startswith("vendor_a_") and n != "vendor_a_mitigated")
    short = VENDOR_A.removeprefix("vendor_a_")
    algo_label = next((a.label for a in ALGORITHMS.values() if a.short == short), short)
    algo_label = algo_label[:1].upper() + algo_label[1:]
    labels = {VENDOR_A: f"Model 1 · {algo_label}", "vendor_b_gbm": "Model 2 · Gradient boosting",
              "vendor_a_mitigated": f"Model 3 · {algo_label} + fairness thresholds"}
    colors = {VENDOR_A: SLOTS[0], "vendor_b_gbm": SLOTS[1], "vendor_a_mitigated": SLOTS[2]}
    MODEL_ORDER[:] = names
    MODEL_COLOR.clear(); MODEL_COLOR.update({n: colors.get(n, SLOTS[3]) for n in names})
    MODEL_LABEL.clear(); MODEL_LABEL.update({n: labels.get(n, n) for n in names})
# Reader-facing names for the roles in comparison.json. Internally the pipeline keeps the
# industry terms (champion = the model in use, challengers = the alternatives).
ROLE_LABEL = {"champion": "baseline", "challenger": "alternative"}
GATED = ["demographic_parity_difference", "equalized_odds_difference"]
METRIC_LABEL = {
    "demographic_parity_difference": "Demographic parity difference",
    "equalized_odds_difference": "Equalized odds difference",
}
ATTR_LABEL = {"race": "Race", "ethnicity": "Ethnicity", "sex": "Sex", "age_group": "Age"}


# --- Figure helpers ---------------------------------------------------------------

def _layout(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    """Shared chrome. Colors for ink/grid are filled in by the page from CSS tokens."""
    kw.setdefault("hovermode", "closest")
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=8, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        hoverlabel=dict(font_size=13),
        **kw,
    )
    fig.update_xaxes(automargin=True, zeroline=False, showline=True, ticks="")
    fig.update_yaxes(automargin=True, zeroline=False, ticks="")
    return fig


def _fig_json(fig: go.Figure) -> dict:
    return json.loads(fig.to_json())


# --- Data (from the ingest layer) -------------------------------------------------

def data_section(frame: pd.DataFrame, funnel: list[tuple[str, int]]) -> dict:
    steps = pd.DataFrame(funnel, columns=["step", "rows"])
    # Ingest log lines look like "lien_status: first liens only; junior liens are ...":
    # keep the short rule, drop the column name and the rationale.
    steps["step"] = [s.split(": ", 1)[-1].split(";")[0] for s in steps["step"]]
    steps.loc[0, "step"] = "raw HMDA file"
    fig = go.Figure(go.Bar(
        x=steps["rows"], y=steps["step"], orientation="h",
        marker=dict(color="#2a78d6", cornerradius=4),
        text=[f"{n:,}" for n in steps["rows"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br><b>%{x:,} rows</b><extra></extra>",
    ))
    _layout(fig, height=360, showlegend=False, bargap=0.35)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Applications remaining", tickformat=",")

    figs = {"funnel": _fig_json(fig)}
    for col in ("race", "sex"):
        g = (frame.groupby(col)["approved"].agg(["size", "mean"])
             .query("size >= 20").sort_values("mean"))
        lo, hi = _wilson(g["mean"].to_numpy(), g["size"].to_numpy())
        f = go.Figure(go.Scatter(
            x=g["mean"], y=g.index, mode="markers",
            marker=dict(size=10, color="#2a78d6"),
            error_x=dict(type="data", symmetric=False, array=hi - g["mean"],
                         arrayminus=g["mean"] - lo, thickness=2, width=0),
            customdata=g["size"],
            hovertemplate="%{y}<br><b>%{x:.1%}</b> approved<br>n = %{customdata:,}<extra></extra>",
        ))
        _layout(f, height=60 + 44 * len(g), showlegend=False)
        f.update_xaxes(tickformat=".0%", title_text="Actual approval rate (95% CI)")
        figs[f"approval_{col}"] = _fig_json(f)
    return figs


def _wilson(p: np.ndarray, n: np.ndarray, z: float = 1.96):
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


# --- Training (re-fit on the same seeded split) -----------------------------------

def training_section(dataset) -> dict:
    train_df, test_df = train.split(dataset)
    y_test = test_df[dataset.target].to_numpy()
    figs = {}

    # Learning curve: test AUC as the training set grows (fixed-seed subsamples).
    fracs = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    fig = go.Figure()
    fitted = {}
    for name in (VENDOR_A, "vendor_b_gbm"):
        aucs, sizes = [], []
        for frac in fracs:
            sub = train_df.sample(frac=frac, random_state=SEED) if frac < 1 else train_df
            model = build_model(name, dataset).fit(sub)
            aucs.append(roc_auc_score(y_test, model.predict_proba(test_df)))
            sizes.append(len(sub))
        fitted[name] = model  # the frac=1.0 fit, same as ml.train
        fig.add_trace(go.Scatter(
            x=sizes, y=aucs, name=MODEL_LABEL[name], mode="lines+markers",
            line=dict(color=MODEL_COLOR[name], width=2), marker=dict(size=8),
            hovertemplate="%{x:,} training rows<br>test AUC <b>%{y:.3f}</b><extra>"
                          + MODEL_LABEL[name] + "</extra>",
        ))
    _layout(fig)
    fig.update_xaxes(title_text="Training applications", type="log", tickformat=",",
                     tickvals=[500, 1000, 2000, 5000, 10000])
    fig.update_yaxes(title_text="Test ROC AUC")
    figs["learning_curve"] = _fig_json(fig)

    # Gradient boosting: loss after each added tree, train vs. test.
    gbm = fitted["vendor_b_gbm"].pipeline
    prep, clf = gbm.named_steps["prep"], gbm.named_steps["clf"]
    X_tr, X_te = prep.transform(train_df[dataset.features]), prep.transform(test_df[dataset.features])
    y_tr = train_df[dataset.target].to_numpy()
    tr_loss = [log_loss(y_tr, p[:, 1]) for p in clf.staged_predict_proba(X_tr)]
    te_loss = [log_loss(y_test, p[:, 1]) for p in clf.staged_predict_proba(X_te)]
    trees = np.arange(1, len(te_loss) + 1)
    fig = go.Figure()
    for loss, label, color in ((tr_loss, "Training rows", SLOTS[1]), (te_loss, "Test rows", SLOTS[0])):
        fig.add_trace(go.Scatter(
            x=trees, y=loss, name=label, mode="lines", line=dict(color=color, width=2),
            hovertemplate="after %{x} trees<br>log-loss <b>%{y:.4f}</b><extra>" + label + "</extra>",
        ))
    _layout(fig, hovermode="x unified")
    fig.update_xaxes(title_text="Trees in the ensemble")
    fig.update_yaxes(title_text="Log-loss (lower is better)")
    figs["gbm_loss"] = _fig_json(fig)
    figs["gbm_trees"] = int(clf.n_iter_)  # early stopping is on by default above 10k rows

    # Permutation importance: AUC lost when one feature's column is shuffled.
    rng = np.random.default_rng(SEED)
    rows = []
    for name in (VENDOR_A, "vendor_b_gbm"):
        model = fitted[name]
        base = roc_auc_score(y_test, model.predict_proba(test_df))
        for feat in dataset.features:
            drops = []
            for _ in range(5):
                shuffled = test_df.copy()
                shuffled[feat] = rng.permutation(shuffled[feat].to_numpy())
                drops.append(base - roc_auc_score(y_test, model.predict_proba(shuffled)))
            rows.append((name, feat, float(np.mean(drops))))
    imp = pd.DataFrame(rows, columns=["model", "feature", "drop"])
    order = imp.groupby("feature")["drop"].max().sort_values().index.tolist()
    fig = go.Figure()
    for name in (VENDOR_A, "vendor_b_gbm"):
        d = imp[imp["model"] == name].set_index("feature").loc[order]
        fig.add_trace(go.Bar(
            x=d["drop"], y=[_feature_label(f) for f in order], orientation="h",
            name=MODEL_LABEL[name], marker=dict(color=MODEL_COLOR[name], cornerradius=4),
            hovertemplate="%{y}<br>AUC drop <b>%{x:.3f}</b><extra>" + MODEL_LABEL[name] + "</extra>",
        ))
    _layout(fig, height=480, barmode="group", bargap=0.3, bargroupgap=0.1)
    fig.update_xaxes(title_text="Drop in test AUC when the feature is shuffled")
    figs["importance"] = _fig_json(fig)
    figs |= _sigmoid_fig(fitted[VENDOR_A], test_df, dataset)
    figs |= _boosting_figs(fitted["vendor_b_gbm"], train_df, test_df, dataset)
    return figs


def _sigmoid_fig(model, test_df: pd.DataFrame, dataset) -> dict:
    """Vendor A (logistic regression): the sigmoid, with real test applicants placed on it
    at their own weighted sum w·x + b."""
    if VENDOR_A != "vendor_a_logreg":
        return {}
    prep, clf = model.pipeline.named_steps["prep"], model.pipeline.named_steps["clf"]
    z = clf.decision_function(prep.transform(test_df[dataset.features]))
    y = test_df[dataset.target].to_numpy()
    lo, hi = float(np.floor(min(z.min(), -4))), float(np.ceil(max(z.max(), 4)))
    grid = np.linspace(lo, hi, 300)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=1 / (1 + np.exp(-grid)), mode="lines", name="σ(z) = 1 / (1 + e⁻ᶻ)",
                             line=dict(color="#898781", width=2), hoverinfo="skip"))
    rng = np.random.default_rng(SEED)
    for outcome, label, color in ((1, "Truly approved", SLOTS[0]), (0, "Truly denied", SLOTS[1])):
        idx = np.flatnonzero(y == outcome)
        idx = rng.choice(idx, size=min(len(idx), 500), replace=False)
        p = 1 / (1 + np.exp(-z[idx]))
        # Plotted at the actual label (1 or 0), jittered, so the overlap is visible.
        band = outcome + rng.uniform(-0.035, 0.035, len(idx)) + (0.06 if outcome else -0.06)
        fig.add_trace(go.Scatter(
            x=z[idx], y=band, mode="markers", name=f"{label} (sample of {len(idx)})",
            marker=dict(size=6, color=color, opacity=0.5, line=dict(width=0)), customdata=p,
            hovertemplate="w·x + b = %{x:.2f}<br>P(approve) = <b>%{customdata:.2f}</b><extra>" + label + "</extra>",
        ))
    fig.add_hline(y=0.5, line=dict(color="#d03b3b", width=1.5, dash="dash"),
                  annotation_text="approve if P ≥ 0.5", annotation_position="top left")
    fig.add_vline(x=0, line=dict(color="#c3c2b7", width=1, dash="dot"))
    _layout(fig, height=400)
    fig.update_xaxes(title_text="z = w·x + b: the applicant's weighted sum of features")
    fig.update_yaxes(title_text="P(approve) · dots at their actual label", range=[-0.14, 1.14],
                     tickvals=[0, 0.25, 0.5, 0.75, 1])
    return {"sigmoid": _fig_json(fig)}


def _boosting_figs(model, train_df: pd.DataFrame, test_df: pd.DataFrame, dataset) -> dict:
    """Vendor B: how much error is left for the next tree after each stage, and two real
    applicants' scores as trees are added."""
    prep, clf = model.pipeline.named_steps["prep"], model.pipeline.named_steps["clf"]
    y_tr = train_df[dataset.target].to_numpy()
    resid = [float(np.abs(y_tr - p[:, 1]).mean())
             for p in clf.staged_predict_proba(prep.transform(train_df[dataset.features]))]
    m = len(resid)
    out = {"gbm_resid": {"r1": resid[0], "r2": resid[1], "rM": resid[-1], "M": m,
                         "base": float(np.abs(y_tr - y_tr.mean()).mean())}}

    X_te = prep.transform(test_df[dataset.features])
    stages = np.stack([p[:, 1] for p in clf.staged_predict_proba(X_te)], axis=1)  # rows x trees
    y_te = test_df[dataset.target].to_numpy()
    final = stages[:, -1]
    picks = [
        ("A truly approved applicant", SLOTS[0], np.flatnonzero(y_te == 1)[np.argmax(final[y_te == 1])]),
        ("A truly denied applicant", SLOTS[1], np.flatnonzero(y_te == 0)[np.argmin(final[y_te == 0])]),
    ]
    fig = go.Figure()
    trees = np.arange(1, m + 1)
    for label, color, i in picks:
        fig.add_trace(go.Scatter(
            x=trees, y=stages[i], name=label, mode="lines", line=dict(color=color, width=2),
            hovertemplate="after %{x} trees<br>P(approve) <b>%{y:.3f}</b><extra>" + label + "</extra>",
        ))
    fig.add_hline(y=0.5, line=dict(color="#d03b3b", width=1.5, dash="dash"),
                  annotation_text="cut-off 0.5", annotation_position="bottom right")
    _layout(fig, height=340, hovermode="x unified")
    fig.update_xaxes(title_text="Trees added so far")
    fig.update_yaxes(title_text="P(approve)", range=[0, 1])
    out["gbm_path"] = _fig_json(fig)
    return out


def mitigation_section(dataset) -> dict:
    """Re-fit the mitigated model on the training split and chart the threshold each
    intersectional group gets on Vendor A's score."""
    train_df, _ = train.split(dataset)
    m = build_model("vendor_a_mitigated", dataset).fit(train_df)
    sizes = m._sensitive(train_df).value_counts()
    rows = []
    for group, rule in m.optimizer.interpolated_thresholder_.interpolation_dict.items():
        t0 = max(float(rule["operation0"].threshold), 0.0)
        t1 = max(float(rule["operation1"].threshold), 0.0)
        p0, p1 = float(rule["p0"]), float(rule["p1"])
        rows.append(dict(group=group, lo=min(t0, t1), hi=max(t0, t1), eff=p0 * t0 + p1 * t1,
                         ignore=float(rule["p_ignore"]), n=int(sizes.get(group, 0))))
    d = pd.DataFrame(rows).sort_values("eff")
    short = {"Not Hispanic or Latino": "Not Hisp.", "Hispanic or Latino": "Hisp.",
             "Black or African American": "Black", "NA": "not reported"}
    d["label"] = [" · ".join(short.get(p, p) for p in g.split("|")) for g in d["group"]]

    fig = go.Figure()
    for _, r in d.iterrows():
        fig.add_trace(go.Scatter(x=[r["lo"], r["hi"]], y=[r["label"]] * 2, mode="lines",
                                 showlegend=False, line=dict(color="#c3c2b7", width=4), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=d["eff"], y=d["label"], mode="markers", name="Group's threshold (weighted average)",
        marker=dict(size=10, color=SLOTS[2]),
        customdata=np.stack([d["lo"], d["hi"], d["ignore"], d["n"]], axis=-1),
        hovertemplate="%{y}<br>threshold ≈ <b>%{x:.2f}</b> (randomized between %{customdata[0]:.2f} "
                      "and %{customdata[1]:.2f})<br>%{customdata[3]:,} training rows<extra></extra>",
    ))
    fig.add_vline(x=0.5, line=dict(color="#d03b3b", width=1.5, dash="dash"),
                  annotation_text="Model 1: 0.5", annotation_position="top left")
    _layout(fig, height=110 + 24 * len(d))
    fig.update_xaxes(title_text="Cut-off on Model 1's score (bar: the two thresholds randomized between)",
                     range=[0, 1])
    return {"mitigation_thresholds": _fig_json(fig), "n_mitigation_groups": len(d)}


def _decision_flow_html(comparison: dict, reports: dict[str, pd.DataFrame], policy: dict) -> str:
    """Baseline vs. alternatives (champion vs. challengers in code), step by step: every model through the same gate, then the
    rules ml/compare.py applies, with the branch this build took highlighted."""
    models = comparison["models"]
    champ = next(m for m in models if m["role"] == "champion")
    drop = policy["max_accuracy_drop"]
    floor = champ["accuracy"] - drop
    rows = []
    for m in models:
        g = reports[m["model"]].query("metric in @GATED and group == 'all'")
        passed, total = int(g["passed"].sum()), len(g)
        gate_ok, within = bool(m["gate_passed"]), m["accuracy"] >= floor
        if m["role"] == "champion":
            status = ('<span class="status good">✓ passes: stays in use</span>' if gate_ok else
                      '<span class="status bad">✕ fails: build fails</span>')
        elif gate_ok and within:
            status = '<span class="status good">✓ qualifies</span>'
        else:
            why = "fails the gate" if not gate_ok else f"more than {drop * 100:.0f} points less accurate"
            status = f'<span class="status bad">✕ out: {why}</span>'
        degen = ' <span class="note">(degenerate)</span>' if m.get("degenerate") else ""
        rows.append(f"""<tr><td><span class="sw" style="background:{MODEL_COLOR[m['model']]}"></span>{MODEL_LABEL[m['model']]}</td>
          <td>{ROLE_LABEL[m['role']]}</td><td class="num">{passed} / {total}{degen}</td>
          <td class="num">{m['accuracy']:.1%}</td><td class="num">{'✓' if within else '✕'}</td><td>{status}</td></tr>""")

    eligible = [m for m in models if m["role"] == "challenger" and m["gate_passed"] and m["accuracy"] >= floor]
    best = max(eligible, key=lambda m: m["accuracy"], default=None)
    c_ok = bool(champ["gate_passed"])
    if best is None:
        taken = "A" if c_ok else "D"
    elif c_ok and champ["accuracy"] >= best["accuracy"]:
        taken = "A"
    else:
        taken = "B" if c_ok else "C"
    rules = [
        ("A", "The baseline passes, and no qualifying alternative is more accurate", "Keep the baseline (Model 1)."),
        ("B", "The baseline passes, but a qualifying alternative is more accurate", "Promote that alternative."),
        ("C", "The baseline fails, and at least one alternative qualifies", "Promote the most accurate qualifying alternative."),
        ("D", "The baseline fails, and no alternative qualifies", "Keep the baseline and escalate for human review: nothing safer is available."),
    ]
    rule_html = "".join(
        f'<li class="{"taken" if k == taken else ""}"><span class="rk">{k}</span><div><b>{cond}</b>'
        f'<span>→ {act}</span>{"<em>This build</em>" if k == taken else ""}</div></li>'
        for k, cond, act in rules)
    return f"""
    <h4 class="cm-step"><span class="num">1</span>Every model goes through the same 8 gates</h4>
    <p class="prose">Same training split, same {champ['n']:,} test applicants, same limits. A model also fails if it is
    <i>degenerate</i>: approving more than {policy['max_approval_rate']:.0%} of applicants (or fewer than
    {1 - policy['max_approval_rate']:.0%}), or ranking them with AUC below {policy['min_auc']:.2f}. Approving almost
    everyone would make every group's error rates equal and pass every fairness gate without making real decisions.</p>
    <div class="table-wrap"><table class="flowtbl">
      <tr><th>Model</th><th>Role</th><th>Gates passed</th><th>Accuracy</th><th>Within {drop * 100:.0f} points of baseline<br><small>(≥ {floor:.1%})</small></th><th>Result</th></tr>
      {''.join(rows)}
    </table></div>
    <h4 class="cm-step"><span class="num">2</span>Apply the promotion rules</h4>
    <p class="prose">An alternative <b>qualifies</b> only if it passes all 8 gates <b>and</b> its accuracy is within
    {drop * 100:.0f} points of the baseline's. Fairness can't be bought with a big drop in accuracy, and accuracy can't
    buy an exception to fairness. Then one of four outcomes applies:</p>
    <ol class="rules">{rule_html}</ol>"""


def _decision_reason(comparison: dict, policy: dict) -> str:
    """The recommendation in reader-facing words (comparison.json's reason uses internal names)."""
    decision = comparison["decision"]
    champ = next(m for m in comparison["models"] if m["role"] == "champion")
    base = MODEL_LABEL[champ["model"]].split(" · ")[0]
    floor = champ["accuracy"] - policy["max_accuracy_drop"]
    pts = f"{policy['max_accuracy_drop'] * 100:.0f} points"
    if decision["action"] == "promote":
        best = next(m for m in comparison["models"] if m["model"] == decision["model"])
        label = MODEL_LABEL[best["model"]]
        if not champ["gate_passed"]:
            return (f"{base}, the baseline, fails the gate. {label} passes all 8 gates with accuracy "
                    f"{best['accuracy']:.1%}, within {pts} of {base}'s {champ['accuracy']:.1%} "
                    f"(minimum {floor:.1%}).")
        return (f"{base} passes, but {label} also passes all 8 gates and is more accurate "
                f"({best['accuracy']:.1%} vs {champ['accuracy']:.1%}).")
    if champ["gate_passed"]:
        return f"{base}, the baseline, passes the gate and no alternative is both fair and more accurate."
    return (f"{base}, the baseline, fails the gate, but no alternative passes all 8 gates within {pts} "
            f"of its accuracy. Escalate for human review.")


def _mitigation_table(reports: dict[str, pd.DataFrame], comparison: dict) -> str:
    """The 8 gated gaps, before (Model 1) and after the fairness thresholds (Model 3)."""
    acc = {m["model"]: m["accuracy"] for m in comparison["models"]}
    if "vendor_a_mitigated" not in reports:
        return ""
    rows = []
    for metric in GATED:
        for attr in ATTR_LABEL:
            cells = []
            for name in (VENDOR_A, "vendor_a_mitigated"):
                r = reports[name].query("metric == @metric and attribute == @attr and group == 'all'").iloc[0]
                ok = bool(r["passed"])
                cells.append(f'<td class="num">{r["value"]:.3f} <span class="status {"good" if ok else "bad"}">'
                             f'{"✓" if ok else "✕"}</span></td>')
            rows.append(f"<tr><td>{GATE_LABEL[metric][0]}</td><td>{ATTR_LABEL[attr]}</td>{''.join(cells)}</tr>")
    rows.append(f'<tr class="acc"><td colspan="2">Accuracy</td><td class="num">{acc[VENDOR_A]:.1%}</td>'
                f'<td class="num">{acc["vendor_a_mitigated"]:.1%}</td></tr>')
    return (f'<table class="ba"><tr><th>Gate</th><th>Attribute</th><th>{MODEL_LABEL[VENDOR_A]}</th>'
            f'<th>{MODEL_LABEL["vendor_a_mitigated"]}</th></tr>{"".join(rows)}</table>')


def _feature_label(name: str) -> str:
    return name.replace("_", " ").replace("log ", "log ").capitalize()


# --- Evaluation (from the gate's reports) -----------------------------------------

def evaluation_section(preds: dict[str, pd.DataFrame], reports: dict[str, pd.DataFrame],
                       threshold: float) -> dict:
    figs = {}

    fig = go.Figure()
    for name in MODEL_ORDER:
        p = preds[name]
        fpr, tpr, _ = roc_curve(p["y_true"], p["y_prob"])
        auc = roc_auc_score(p["y_true"], p["y_prob"])
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, name=f"{MODEL_LABEL[name]} (AUC {auc:.2f})", mode="lines",
            line=dict(color=MODEL_COLOR[name], width=2),
            hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra>" + MODEL_LABEL[name] + "</extra>",
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(color="#898781", width=1, dash="dot"), hoverinfo="skip"))
    _layout(fig, height=420)
    fig.update_xaxes(title_text="False positive rate (denials wrongly approved)", range=[0, 1])
    fig.update_yaxes(title_text="True positive rate (approvals caught)", range=[0, 1.01])
    figs["roc"] = _fig_json(fig)

    # The headline: each gated gap with its 95% CI against the limit.
    for metric in GATED:
        fig = go.Figure()
        attrs = list(ATTR_LABEL)
        for i, name in enumerate(MODEL_ORDER):
            r = (reports[name].query("metric == @metric and group == 'all'")
                 .set_index("attribute").loc[attrs])
            y = [ATTR_LABEL[a] for a in attrs]
            fig.add_trace(go.Scatter(
                x=r["value"], y=y, name=MODEL_LABEL[name], mode="markers", orientation="h",
                marker=dict(size=11, color=MODEL_COLOR[name],
                            symbol=["circle" if ok else "x" for ok in r["passed"]],
                            line=dict(width=2, color="rgba(0,0,0,0)")),
                error_x=dict(type="data", symmetric=False, array=r["ci_upper"] - r["value"],
                             arrayminus=r["value"] - r["ci_lower"], thickness=2, width=0,
                             color=MODEL_COLOR[name]),
                customdata=np.stack([r["ci_lower"], r["ci_upper"],
                                     np.where(r["passed"], "pass", "FAIL"),
                                     r["high_group"], r["low_group"]], axis=-1),
                hovertemplate="<b>%{x:.3f}</b> (95% CI %{customdata[0]:.3f}–%{customdata[1]:.3f})"
                              "<br>%{customdata[2]} · widest gap: %{customdata[3]} vs %{customdata[4]}"
                              "<extra>" + MODEL_LABEL[name] + "</extra>",
                offsetgroup=str(i),
            ))
        fig.add_vline(x=threshold, line=dict(color="#d03b3b", width=1.5, dash="dash"),
                      annotation_text=f"limit {threshold:.2f}", annotation_position="bottom right")
        _layout(fig, height=360, scattermode="group", scattergap=0.4)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text=f"{METRIC_LABEL[metric]} (95% CI)", rangemode="tozero")
        figs[f"gap_{metric}"] = _fig_json(fig)

    # Per-group error rates behind equalized odds, one figure per attribute.
    for attr in ATTR_LABEL:
        fig = go.Figure()
        for name in MODEL_ORDER:
            r = reports[name]
            for metric, symbol, label in (("recall", "circle", "TPR"),
                                          ("false_positive_rate", "diamond", "FPR")):
                d = r[(r["attribute"] == attr) & (r["metric"] == metric)].sort_values("group")
                d = d[d["gate_eligible"].astype(bool)]
                fig.add_trace(go.Scatter(
                    x=d["value"], y=[f"{g} · {label}" for g in d["group"]],
                    name=MODEL_LABEL[name], legendgroup=name, showlegend=metric == "recall",
                    mode="markers", orientation="h", marker=dict(size=10, color=MODEL_COLOR[name], symbol=symbol),
                    error_x=dict(type="data", symmetric=False, array=d["ci_upper"] - d["value"],
                                 arrayminus=d["value"] - d["ci_lower"], thickness=1.5, width=0,
                                 color=MODEL_COLOR[name]),
                    customdata=d["n"],
                    hovertemplate="%{y}<br><b>%{x:.3f}</b> · n = %{customdata:,}<extra>"
                                  + MODEL_LABEL[name] + "</extra>",
                ))
        n_rows = len({t for tr in fig.data for t in tr.y})
        _layout(fig, height=90 + 46 * n_rows, scattermode="group", scattergap=0.3)
        fig.update_xaxes(title_text="Rate (95% Wilson CI)", range=[0, 1.02], tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        figs[f"rates_{attr}"] = _fig_json(fig)
    return figs


# --- Inference (how the trained models behave on new applicants) --------------------

def inference_section(preds: dict[str, pd.DataFrame]) -> dict:
    figs = {}
    bins = dict(start=0, end=1.0001, size=0.025)
    for name in MODEL_ORDER:
        p = preds[name]
        fig = go.Figure()
        for outcome, label, color in ((1, "Truly approved", SLOTS[0]), (0, "Truly denied", SLOTS[1])):
            fig.add_trace(go.Histogram(
                x=p.loc[p["y_true"] == outcome, "y_prob"], name=label, xbins=bins,
                histnorm="percent", marker=dict(color=color, line=dict(width=0)),
                hovertemplate="score %{x}<br><b>%{y:.1f}%</b> of " + label.lower() + "<extra></extra>",
            ))
        fig.add_vline(x=0.5, line=dict(color="#898781", width=1.5, dash="dash"),
                      annotation_text="approve ≥ 0.5", annotation_position="top left")
        _layout(fig, height=360, barmode="group", bargap=0.15, bargroupgap=0.05)
        fig.update_xaxes(title_text="Model score: probability of approval", range=[0, 1])
        fig.update_yaxes(title_text="% of applicants in each outcome")
        figs[f"scores_{name}"] = _fig_json(fig)

    # What the 0.5 cut-off means per group: sweep it and watch approval rates diverge.
    p = preds[VENDOR_A].dropna(subset=["race"])
    groups = p["race"].value_counts().loc[lambda s: s >= 100].index.tolist()
    cuts = np.round(np.arange(0.30, 0.951, 0.01), 2)
    fig = go.Figure()
    for i, g in enumerate(groups):
        s = p.loc[p["race"] == g, "y_prob"].to_numpy()
        fig.add_trace(go.Scatter(
            x=cuts, y=[(s >= c).mean() for c in cuts], name=f"{g} (n={len(s):,})", mode="lines",
            line=dict(color=SLOTS[i % len(SLOTS)], width=2),
            hovertemplate="%{y:.1%}<extra>" + html.escape(g) + "</extra>",
        ))
    fig.add_vline(x=0.5, line=dict(color="#898781", width=1.5, dash="dash"),
                  annotation_text="deployed cut-off", annotation_position="bottom right")
    _layout(fig, height=400, hovermode="x unified")
    fig.update_xaxes(title_text="Approval cut-off on Model 1's score")
    fig.update_yaxes(title_text="Share of group approved", tickformat=".0%")
    figs["threshold_sweep"] = _fig_json(fig)

    # Mitigation: false positive rate per group, before (Vendor A) and after.
    rows = []
    for attr in ATTR_LABEL:
        for name in (VENDOR_A, "vendor_a_mitigated"):
            d = preds[name].dropna(subset=[attr])
            denied = d[d["y_true"] == 0]
            counts = denied[attr].value_counts()
            for g, sub in denied.groupby(attr):
                if counts[g] >= 30:
                    rows.append((attr, g, name, sub["y_pred"].mean(), len(sub)))
    m = pd.DataFrame(rows, columns=["attr", "group", "model", "fpr", "n"])
    m["label"] = m["attr"].map(ATTR_LABEL) + " · " + m["group"]
    order = m.drop_duplicates("label")["label"]  # attribute order, then group
    wide = m.pivot_table(index="label", columns="model", values="fpr").dropna().reindex(order).dropna()
    fig = go.Figure()
    for label in wide.index:  # connector line behind the two dots
        fig.add_trace(go.Scatter(
            x=wide.loc[label].to_numpy(), y=[label, label], mode="lines", showlegend=False,
            line=dict(color="#c3c2b7", width=2), hoverinfo="skip"))
    for name in (VENDOR_A, "vendor_a_mitigated"):
        d = m[m["model"] == name].set_index("label").loc[wide.index]
        fig.add_trace(go.Scatter(
            x=d["fpr"], y=d.index, name=MODEL_LABEL[name], mode="markers",
            marker=dict(size=11, color=MODEL_COLOR[name]), customdata=d["n"],
            hovertemplate="%{y}<br>FPR <b>%{x:.1%}</b> · %{customdata} truly-denied<extra>"
                          + MODEL_LABEL[name] + "</extra>",
        ))
    _layout(fig, height=80 + 40 * len(wide))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="False positive rate: truly-denied applicants the model approves",
                     tickformat=".0%")
    figs["mitigation"] = _fig_json(fig)
    return figs


# --- Page assembly ------------------------------------------------------------------

def _model_cards(comparison: dict) -> str:
    out = []
    for m in sorted(comparison["models"], key=lambda m: MODEL_ORDER.index(m["model"])):
        ok = m["gate_passed"]
        status = ('<span class="status good">✓ Pass</span>' if ok else
                  f'<span class="status bad">✕ Fail ×{m["n_failures"]}</span>')
        fails = "".join(f"<li>{html.escape(f.removeprefix('FAIL '))}</li>" for f in m.get("failures", []))
        out.append(f"""
      <article class="model" style="--swatch:{MODEL_COLOR[m['model']]}">
        <header><span class="swatch"></span><h4>{MODEL_LABEL[m['model']]}</h4>
          <span class="role">{ROLE_LABEL[m['role']]}</span></header>
        <dl>
          <div><dt>Accuracy</dt><dd>{m['accuracy']:.1%}</dd></div>
          <div><dt>ROC AUC</dt><dd>{m['roc_auc']:.3f}</dd></div>
          {f"<div><dt>Precision</dt><dd>{m['precision']:.1%}</dd></div>" if 'precision' in m else ''}
          {f"<div><dt>Recall</dt><dd>{m['recall']:.1%}</dd></div>" if 'recall' in m else ''}
          <div><dt>Approves</dt><dd>{m['approval_rate']:.1%}</dd></div>
          <div><dt>Gate</dt><dd>{status}</dd></div>
        </dl>
        {f'<ul class="fails">{fails}</ul>' if fails else ''}
      </article>""")
    return "".join(out)


RATE_LABEL = {"selection_rate": "approval rate", "false_positive_rate": "false-positive rate",
              "true_positive_rate": "true-positive rate", "recall": "true-positive rate"}
GATE_LABEL = {"demographic_parity_difference": ("Demographic parity", "gap in approval rate"),
              "equalized_odds_difference": ("Equalized odds", "gap in true- or false-positive rate")}


def _gates_html(comparison: dict, reports: dict[str, pd.DataFrame]) -> tuple[str, str]:
    """The 8 gates (gated metric x attribute) per model as a tile grid, plus <option>s
    for the model switcher. Champion first and visible; the others start hidden."""
    grids, options = [], []
    for i, m in enumerate(comparison["models"]):
        name = m["model"]
        gates = reports[name].query("metric in @GATED and group == 'all'").set_index(["metric", "attribute"])
        attrs = [a for a in ATTR_LABEL if a in gates.index.get_level_values("attribute")]
        passed = int(gates["passed"].sum())
        tiles = ['<div class="corner"></div>'] + [f'<div class="colh">{ATTR_LABEL[a]}</div>' for a in attrs]
        for metric in GATED:
            title, sub = GATE_LABEL[metric]
            tiles.append(f'<div class="rowh">{title}<span>{sub}</span></div>')
            for a in attrs:
                g = gates.loc[(metric, a)]
                ok = bool(g["passed"])
                rate = RATE_LABEL.get(g.get("rate"), g.get("rate", ""))
                widest = (f'{html.escape(str(g["high_group"]))} {g["high_value"]:.1%} vs '
                          f'{html.escape(str(g["low_group"]))} {g["low_value"]:.1%} ({rate})'
                          if pd.notna(g.get("high_group")) else "")
                tiles.append(f"""
          <div class="gate {'pass' if ok else 'fail'}">
            <div class="gate-top"><span class="where">{ATTR_LABEL[a]} · {title}</span>
              <span class="status {'good' if ok else 'bad'}">{'✓ Pass' if ok else '✕ Fail'}</span></div>
            <div class="gate-val">{g['value']:.3f}</div>
            <div class="gate-meter" aria-hidden="true"><i style="width:{min(g['value'] / (2 * g['threshold']), 1):.0%}"></i><b></b></div>
            <div class="gate-ci">limit {g['threshold']:.2f} · 95% CI {g['ci_lower']:.3f}–{g['ci_upper']:.3f}</div>
            <div class="gate-why">{widest}</div>
          </div>""")
        role = "baseline · decides the build" if m["role"] == "champion" else ROLE_LABEL[m["role"]]
        grids.append(f"""
      <div class="gates" data-model="{name}"{'' if i == 0 else ' hidden'}>
        <p class="gates-head"><b>{passed} of {len(gates)}</b> gates passed · {MODEL_LABEL[name]} <span class="role">({role})</span></p>
        <div class="gate-grid" style="--cols:{len(attrs)}">{''.join(tiles)}
        </div>
      </div>""")
        options.append(f'<option value="{name}">{MODEL_LABEL[name]} ({ROLE_LABEL[m["role"]]}): '
                       f'{passed}/{len(gates)} passed</option>')
    return "".join(grids), "".join(options)


def _confusion_html(comparison: dict, preds: dict[str, pd.DataFrame],
                    reports: dict[str, pd.DataFrame]) -> tuple[str, str]:
    """Per-group confusion matrices for every (model, attribute), each followed by the
    arithmetic that turns them into the two gated gaps and the gate verdict. Champion
    and age start visible; the page's selects switch panels."""
    roles = {m["model"]: m["role"] for m in comparison["models"]}
    panels = []
    for name in MODEL_ORDER:
        for attr in ATTR_LABEL:
            rows = preds[name].dropna(subset=[attr])
            gates = reports[name].query("attribute == @attr and group == 'all' and metric in @GATED")
            gates = gates.set_index("metric")
            gated = {m: set(gates.loc[m, "groups_gated"] or []) for m in GATED}
            if any(len(v) < 2 for v in gated.values()):
                continue  # gap undefined with fewer than 2 gated groups; the gate tiles say so

            stats = {}
            for g, d in rows.groupby(rows[attr].astype(str)):
                y, p = d["y_true"].astype(bool), d["y_pred"].astype(bool)
                tp, fn = int((y & p).sum()), int((y & ~p).sum())
                fp, tn = int((~y & p).sum()), int((~y & ~p).sum())
                stats[g] = dict(n=len(d), tp=tp, fn=fn, fp=fp, tn=tn,
                                sel=(tp + fp) / len(d),
                                tpr=tp / (tp + fn) if tp + fn else np.nan,
                                fpr=fp / (fp + tn) if fp + tn else np.nan)
            order = sorted(stats, key=lambda g: -stats[g]["n"])

            def extremes(rate, metric):
                vals = {g: stats[g][rate] for g in order if g in gated[metric]}
                hi, lo = max(vals, key=vals.get), min(vals, key=vals.get)
                return hi, lo, vals[hi] - vals[lo]

            def fmt(rate, metric):
                hi, lo, gap = extremes(rate, metric)
                return (f'{html.escape(hi)} <b>{stats[hi][rate]:.3f}</b> − {html.escape(lo)} '
                        f'<b>{stats[lo][rate]:.3f}</b> = <b>{gap:.3f}</b>'), gap, (hi, lo)

            dp, eo = gates.loc["demographic_parity_difference"], gates.loc["equalized_odds_difference"]
            limit = float(dp["threshold"])
            sel_txt, _, dp_pair = fmt("sel", "demographic_parity_difference")
            tpr_txt, tpr_gap, tpr_pair = fmt("tpr", "equalized_odds_difference")
            fpr_txt, fpr_gap, fpr_pair = fmt("fpr", "equalized_odds_difference")
            eo_pair = fpr_pair if fpr_gap >= tpr_gap else tpr_pair
            marks = {g: set() for g in order}
            for g in dp_pair:
                marks[g].add("sel")
            for g in eo_pair:
                marks[g].add("fpr" if fpr_gap >= tpr_gap else "tpr")

            cards = []
            for g in order:
                s = stats[g]
                in_dp = g in gated["demographic_parity_difference"]
                in_eo = g in gated["equalized_odds_difference"]
                tag = ("gated: both metrics" if in_eo else
                       "gated: parity only (too few denials for odds)" if in_dp else
                       "too small to gate (shown, not counted)")
                rate = lambda k, v: (f'<span class="{"hit" if k in marks[g] else ""}">'
                                     f'{"—" if pd.isna(v) else f"{v:.3f}"}</span>')
                cards.append(f"""
            <div class="cm{'' if in_dp else ' ungated'}">
              <div class="cm-head"><b>{html.escape(g)}</b><span>n = {s['n']:,}</span></div>
              <div class="cm-tag">{tag}</div>
              <table class="cm-mx">
                <tr><th></th><th>Model approves</th><th>Model denies</th></tr>
                <tr><th>Lender approved</th><td class="ok">TP <b>{s['tp']:,}</b></td><td class="err">FN <b>{s['fn']:,}</b></td></tr>
                <tr><th>Lender denied</th><td class="err">FP <b>{s['fp']:,}</b></td><td class="ok">TN <b>{s['tn']:,}</b></td></tr>
              </table>
              <dl class="cm-rates">
                <div><dt>Selection</dt><dd>{rate('sel', s['sel'])}</dd></div>
                <div><dt>TPR</dt><dd>{rate('tpr', s['tpr'])}</dd></div>
                <div><dt>FPR</dt><dd>{rate('fpr', s['fpr'])}</dd></div>
              </dl>
            </div>""")

            def verdict(r):
                ok = bool(r["passed"])
                return (f'<span class="status {"good" if ok else "bad"}">'
                        f'{"✓ Pass" if ok else "✕ Fail"}</span> '
                        f'<span class="cm-ci">{r["value"]:.3f} {"≤" if ok else ">"} {limit:.2f} · '
                        f'95% CI {r["ci_lower"]:.3f}–{r["ci_upper"]:.3f}</span>')

            dp_ok, eo_ok = bool(dp["passed"]), bool(eo["passed"])
            driver = "false-positive" if fpr_gap >= tpr_gap else "true-positive"
            if roles[name] == "champion":
                consequence = ("Both gates pass for this attribute, so it does not block the build."
                               if dp_ok and eo_ok else
                               "This is the baseline, the model in use, so one failed gate is enough to <b>fail the "
                               "build</b> and send the pipeline to look for an alternative that passes "
                               '(<a href="#decision">decision below</a>).')
            else:
                consequence = ("Both gates pass for this attribute, which keeps this alternative "
                               "eligible for promotion if it passes the other attributes too."
                               if dp_ok and eo_ok else
                               "A failed gate disqualifies this alternative: it cannot be promoted, "
                               "whatever its accuracy.")
            why = ""
            if dp_ok and not eo_ok:
                why = (f"<p class=\"cm-why\">Approval rates are close, so demographic parity passes. "
                       f"But the {driver} rates are not: the model's mistakes fall unevenly, and "
                       f"equalized odds catches what parity misses.</p>")

            panels.append(f"""
      <div class="cmset" data-model="{name}" data-attr="{attr}"{'' if (name == MODEL_ORDER[0] and attr == 'age_group') else ' hidden'}>
        <h4 class="cm-step"><span class="num">1</span>Count each group's outcomes on the test set</h4>
        <div class="cm-grid">{''.join(cards)}
        </div>
        <h4 class="cm-step"><span class="num">2</span>Turn the rates into the two gated gaps</h4>
        <div class="cm-math">
          <div><div class="cm-name">Demographic parity <small>largest gap in selection rate</small></div>
            <p>{sel_txt}</p>{verdict(dp)}</div>
          <div><div class="cm-name">Equalized odds <small>larger of the TPR gap and the FPR gap</small></div>
            <p>TPR: {tpr_txt}<br>FPR: {fpr_txt}<br>max({tpr_gap:.3f}, {fpr_gap:.3f}) = <b>{max(tpr_gap, fpr_gap):.3f}</b></p>{verdict(eo)}</div>
        </div>
        <h4 class="cm-step"><span class="num">3</span>What the verdict means</h4>
        {why}<p class="cm-why">{consequence}</p>
      </div>""")
    return "".join(panels), "".join(
        f'<option value="{n}">{MODEL_LABEL[n]} ({ROLE_LABEL[roles[n]]})</option>' for n in MODEL_ORDER)


# Readable value of each engineered feature, for the worked training example.
def _money(log_k: float, thousands: bool = False) -> str:
    v = np.expm1(log_k) * (1000 if thousands else 1)
    return f"${v:,.0f}"


FEATURE_DISPLAY = {
    "log_loan_amount": ("Loan amount", lambda v: _money(v)),
    "log_income": ("Income", lambda v: _money(v, thousands=True)),
    "log_property_value": ("Property value", lambda v: _money(v)),
    "loan_to_value_ratio": ("Loan-to-value", lambda v: f"{v:.0f}%"),
    "debt_to_income_ratio": ("Debt-to-income", lambda v: f"{v:.0f}%"),
    "loan_term": ("Term", lambda v: f"{v / 12:.0f} years"),
    "loan_type": ("Loan type", {"1": "Conventional", "2": "FHA", "3": "VA", "4": "USDA"}.get),
    "loan_purpose": ("Purpose", {"1": "Purchase", "31": "Refinance", "32": "Cash-out refi"}.get),
    "conforming_loan_limit": ("Conforming", {"C": "Yes", "NC": "No"}.get),
    "preapproval": ("Preapproval", {"1": "Requested", "2": "Not requested"}.get),
    "has_coapplicant": ("Co-applicant", {"yes": "Yes", "no": "No"}.get),
}


def _learning_loop_html(frame: pd.DataFrame, preds: pd.DataFrame, features: list[str],
                        n_train: int, short: str) -> str:
    """Two real test applicants walked through predict -> compare -> update: one the model
    gets right, one it confidently gets wrong (that is where learning comes from)."""
    p = preds.set_index("row_id")
    picks = [
        ("right", p[(p.y_true == 1) & (p.y_pred == 1)], 0.90),
        ("wrong", p[(p.y_true == 0) & (p.y_pred == 1)], 0.80),
    ]
    out = []
    for i, (kind, pool, target) in enumerate(picks):
        row_id = (pool["y_prob"] - target).abs().idxmin()
        prob, y = float(p.loc[row_id, "y_prob"]), int(p.loc[row_id, "y_true"])
        loss = -np.log(prob if y == 1 else 1 - prob)
        x = frame.loc[row_id]
        cells = []
        for f in features:
            label, fmt = FEATURE_DISPLAY.get(f, (f, str))
            v = x[f]
            shown = "missing → imputed" if pd.isna(v) else (fmt(v) or str(v))
            cells.append(f"<li><span>{label}</span><b>{html.escape(str(shown))}</b></li>")
        label = "Approved" if y == 1 else "Denied"
        verdict = ("Right, and confident: small loss, so the update is small."
                   if kind == "right" else
                   "Wrong, and confident: large loss, so the update is large.")
        out.append(f"""
      <div class="loop" data-example="{kind}"{'' if i == 0 else ' hidden'}>
        <div class="step"><span class="num">1</span><div>
          <h4>A labeled example goes in, a prediction comes out</h4>
          <div class="flowrow">
            <div class="example"><div class="cap">Labeled example · application #{row_id}</div>
              <ul class="feats">{''.join(cells)}</ul>
              <div class="label-chip {('yes' if y == 1 else 'no')}">Label: {label}<small>from action_taken = {'1/2' if y == 1 else '3'}</small></div>
            </div>
            <div class="arrow" aria-hidden="true">→</div>
            <div class="modelbox"><div class="cap">Model</div><b>{MODEL_LABEL[VENDOR_A]}</b>
              <small>sees the features only, never the label or race, ethnicity, sex, age</small></div>
            <div class="arrow" aria-hidden="true">→</div>
            <div class="pred"><div class="cap">Prediction</div><b>P(approve) = {prob:.2f}</b>
              <small>→ {'approve' if prob >= 0.5 else 'deny'}</small></div>
          </div>
        </div></div>
        <div class="step"><span class="num">2</span><div>
          <h4>Compare the prediction with the actual label, then update the model</h4>
          <div class="flowrow">
            <div class="vs"><span>Predicted <b>{prob:.2f}</b></span><span>vs.</span>
              <span>Actual <b>{y}</b> ({label.lower()})</span></div>
            <div class="arrow" aria-hidden="true">→</div>
            <div class="loss"><div class="cap">Log-loss</div><b>{loss:.2f}</b>
              <small>−log({'p' if y == 1 else '1 − p'}). {verdict}</small></div>
          </div>
          <p class="update">{ALGO_UPDATE.get(short, '')}</p>
        </div></div>
        <div class="step"><span class="num">3</span><div>
          <h4>Repeat for every training example</h4>
          <p>The same loop runs over all <b>{n_train:,}</b> training applications until the
          total loss stops improving (<a href="#training">loss curve below</a>). Then the model
          is frozen and scored on the <b>{len(preds):,}</b> held-out test applications it never
          saw. This applicant is one of them.</p>
        </div></div>
      </div>""")
    return "".join(out)


def build(dataset_name: str, out_dir: Path) -> Path:
    reports_dir = train.REPORTS_DIR / dataset_name
    comparison = json.loads((reports_dir / "comparison.json").read_text())
    _register_models(comparison)
    config = load_model_config()
    preds = {m: pd.read_csv(reports_dir / m / "predictions.csv") for m in MODEL_ORDER}
    reports = {m: pd.DataFrame(json.loads((reports_dir / m / "fairness_report.json").read_text()))
               for m in MODEL_ORDER}
    gap_rows = reports[MODEL_ORDER[0]].query("metric in @GATED and group == 'all'")
    threshold = float(gap_rows["threshold"].iloc[0])

    figs = {}
    has_data = config.dataset_path.exists()
    n_train = round(len(preds[VENDOR_A]) / train.TEST_SIZE * (1 - train.TEST_SIZE))  # refined below
    loop_html = '<p class="note">The worked example needs the raw HMDA file and was skipped in this build.</p>'
    if has_data:
        frame, funnel = clean(load_raw(config.dataset_path))
        figs |= data_section(frame, funnel)
        dataset = ingest.load_dataset(dataset_name, config)
        figs |= training_section(dataset)
        figs |= mitigation_section(dataset)
        features = [FEATURE_CATALOG[c] for c in config.features]
        n_train = len(train.split(dataset)[0])
        loop_html = _learning_loop_html(frame, preds[VENDOR_A], features, n_train,
                                        VENDOR_A.removeprefix("vendor_a_"))
    figs |= evaluation_section(preds, reports, threshold)
    figs |= inference_section(preds)

    gates_html, gate_options = _gates_html(comparison, reports)
    confusion_html, confusion_options = _confusion_html(comparison, preds, reports)
    resid = figs.pop("gbm_resid", None)
    resid_vals = {}
    for k in ("base", "r1", "r2", "rM"):
        v = resid[k] if resid else None
        resid_vals[f"gbm_{k}"] = f"{v:.3f}" if v is not None else "—"
        resid_vals[f"gbm_{k}_w"] = f"{v / resid['base']:.0%}" if v is not None else "0%"
    n_mit_groups = figs.pop("n_mitigation_groups", "each")
    policy = load_policy(THRESHOLDS_PATH, dataset_name, config)
    run, decision = comparison["run"], comparison["decision"]
    champ = next(m for m in comparison["models"] if m["role"] == "champion")
    n_test = champ["n"]
    values = {
        "plotly_version": get_plotlyjs_version(),
        "run_id": html.escape(run["run_id"]),
        "run_date": run["created_at"][:10],
        "commit": (run.get("commit_sha") or "")[:7],
        "build_status": "passed" if run["build_passed"] else "failed",
        "build_class": "good" if run["build_passed"] else "bad",
        "build_icon": "✓" if run["build_passed"] else "✕",
        "champion": MODEL_LABEL[run["champion"]],
        "decision_action": decision["action"].capitalize(),
        "decision_model": MODEL_LABEL.get(decision["model"], decision["model"]),
        "decision_reason": html.escape(_decision_reason(comparison, policy)),
        "n_test": f"{n_test:,}",
        "threshold": f"{threshold:.2f}",
        "gbm_trees": figs.pop("gbm_trees", "up to 200"),
        "model_cards": _model_cards(comparison),
        "vendor_a": VENDOR_A,
        "n_train": f"{n_train:,}",
        "vendor_a_label": MODEL_LABEL[VENDOR_A],
        "vendor_a_algo": MODEL_LABEL[VENDOR_A].split(" · ", 1)[1],
        "vendor_a_math": ALGO_MATH.get(VENDOR_A.removeprefix("vendor_a_"), ""),
        "score_options": "".join(f'<option value="{n}">{MODEL_LABEL[n]}</option>' for n in MODEL_ORDER),
        "learning_loop": loop_html,
        "n_features": len(config.features),
        "gates_html": gates_html,
        "gate_options": gate_options,
        "confusion_html": confusion_html,
        "confusion_options": confusion_options,
        **resid_vals,
        "n_mit_groups": n_mit_groups,
        "mitigation_table": _mitigation_table(reports, comparison),
        "decision_flow": _decision_flow_html(comparison, reports, policy),
        "training_note": "" if has_data else
            '<p class="note">Training charts need the raw HMDA file and were skipped in this build.</p>',
        "figs_json": json.dumps(figs, separators=(",", ":")).replace("</", "<\\/"),
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", str(value))

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(figs)} charts)")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the static results page.")
    parser.add_argument("--dataset", choices=ingest.DATASET_NAMES, default="hmda")
    parser.add_argument("--out", type=Path, default=WEB_DIR / "dist")
    args = parser.parse_args(argv)
    build(args.dataset, args.out)


if __name__ == "__main__":
    main()
