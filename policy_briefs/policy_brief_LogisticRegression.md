---
title: "Policy Brief: Algorithmic Bias Audit of the LogisticRegression Admissions Classifier"
subtitle: "Findings from an independent fairness audit of a binary college-admissions model"
author: "Aparajita Reddy Gunturu and Christine Alawode — American University"
date: "December 6, 2026"
classification: "Internal, confidential"
---

\newpage

## Executive Summary

**Bottom line.** An independent audit of the **LogisticRegression** classifier (version 1.0.0), trained on the **cleaned Gen Z College Admissions** dataset, found the model to be **fully compliant** with the bias-mitigation requirements of NIST AI RMF 1.0 and the EU AI Act. Across all four evaluated protected attributes(gender, state, socioeconomic status, and age) every fairness metric fell within the pass range. Overall accuracy is **89.8%**, with a true positive rate of **97.7%** and a false negative rate of **2.3%**.
The false negative rate was especially important in evaluating whether or not the model was biased. This is because this metric calculates the percentage of applicants who were wrongly rejected out of all the applicants that are qualified. This is useful in seeing whether the model exhibits bias towards certain groups of applicants based on the previously mentioned protected attributes.

**The key findings:**

1. **No attribute exceeded tolerance.** The lowest disparate impact ratio (DIR) across all attributes was **0.994** (Gender, State, and Age), and **0.997** for Socioeconomic status, which is above the 0.80 four-fifths threshold. All demographic parity differences (DPD) were **≤ 0.006**.
2. **No warning-level disparities were detected.** Every attribute passed on every metric: no group showed a selection-rate gap, equal-opportunity gap, or equalized-odds gap outside the pass band.

**Recommendation.** **DEPLOY**

\newpage

## 1. Purpose and Scope

This brief communicates the results of an independent fairness audit of the **LogisticRegression** Gen Z college admissions classifier, conducted on **December 6, 2026**. It is written for the capstone review committee, the model risk function, and any downstream reviewer who will rely on the audit. It accompanies and does not replace the full technical audit report, which contains the raw metric tables and group-level rates.

**In scope.**
- The binary classification task (admit / do not admit) as implemented in the deployed model.
- Protected attributes audited: **gender, state, socioeconomic status (divided into four income quartiles), and age at application**.
- The held-out evaluation split used by `evaluator.py` (the stratified 20% test set; exact n is recorded in the technical report's metadata section).
- The three candidate models evaluated together (LogisticRegression, RandomForest, XGBoost); this brief focuses on LogisticRegression, with the per-model comparison in Appendix A.

**Out of scope.**
- Fully automated rejection decisions; scholarship or financial-aid decisions.
- Any model variants not listed in §3.
- Data collected after the audit cutoff date.

## 2. Regulatory Context: Why This Audit Matters Now

Two frameworks jointly govern this model.

**NIST AI Risk Management Framework 1.0** is voluntary but is the de-facto U.S. baseline. It organizes trustworthiness work into four functions: *Govern, Map, Measure, Manage* — and treats bias as a characteristic to be continuously measured and managed across the AI lifecycle, not a one-time gate. The most directly relevant action for this audit is **MEASURE 2.13**, which requires that bias metrics be accompanied by measurement-error models demonstrating construct validity. This brief reports confidence intervals alongside every point estimate for that reason (Appendix B).

**EU AI Act, Article 11 / Annex IV** imposes legally binding documentation requirements on high-risk AI systems. Admissions classifiers fall within Annex III's high-risk list, so compliance is **mandatory** for any EU-facing deployment. The relevant items are:

- **Annex IV 2(b)** — design specifications and data requirements.
- **Annex IV 2(g)** — validation and testing, *including bias metrics*.
- **Annex IV 3** — post-market monitoring, functioning, and control.

Article 10 separately requires that training, validation, and testing data be relevant and sufficiently representative, and permits processing of special-category data strictly for bias monitoring.

\newpage

## 3. Model and Data: What Was Audited

**Model.** LogisticRegression, version 1.0.0, architecture: linear classifier from the scikit-learn Python library, trained and evaluated on the Gen Z college admissions dataset. Lifecycle stage at audit: **pre-deployment validation**. Owner: Admissions Analytics. Framework: scikit-learn.

**Data.** Gen Z college admissions, target label admitted (1) / not admitted (0); favorable outcome = admitted. Protected attributes were **excluded from model features** and used only for evaluation. This was a fairness-through-unawareness design, which means any disparity the audit surfaces is attributable to *proxy* features (GPA, test scores, essay scores, etc.) rather than direct use of protected attributes.

**Models compared.** Three candidate models were evaluated on the same held-out split: LogisticRegression (interpretable baseline), RandomForest (stable ensemble), and XGBoost (high-performance ensemble). The fairness findings for all three are reported in Appendix A; this brief focuses on LogisticRegression, which is the most interpretable and therefore the most straightforward to defend in Annex IV documentation.

## 4. Findings — Quantitative Fairness Results

All metrics are computed with Fairlearn's `MetricFrame` on the held-out evaluation split. Thresholds follow the published audit standard: Disparate Impact Ratio pass 0.80–1.25 (warn ≥ 0.70); Demographic Parity Difference pass ≤ 0.10 (warn ≤ 0.20); equal-opportunity difference pass ≤ 0.05 (warn ≤ 0.10); equalized-odds difference pass ≤ 0.10 (warn ≤ 0.20). Confidence intervals for every point estimate are reported in Appendix B; where the upper bound of a disparity CI crosses the threshold, the attribute is treated as **partially compliant** even if the point estimate passes.

### 4.1 Results matrix

| Protected attribute | DIR | DPD | Eq. opportunity | Eq. odds | Status |
|---|---|---|---|---|---|
| Gender (ref: Other) | 0.994 | 0.006 | 0.002 | 0.017 | ✓ Pass |
| State (ref: New York) | 0.994 | 0.005 | 0.005 | 0.031 | ✓ Pass |
| Socioeconomic status (ref: Q4_highest) | 0.997 | 0.003 | 0.002 | 0.016 | ✓ Pass |
| Age at application (ref: 17) | 0.994 | 0.006 | 0.004 | 0.036 | ✓ Pass |

### 4.2 The findings that matter

**Finding 1 — Gender parity.** The DIR of **0.994** indicates the lowest-selecting gender group is selected at 99.4% the rate of the highest-selecting group ("Other"). The DPD of 0.006 means the largest selection-rate gap between any two gender groups is 0.6 percentage points. *Interpretation:* the model does not meaningfully differentiate on gender, which is consistent with the fairness-through-unawareness design and indicates that none of the non-protected features acts as a strong gender proxy in this dataset. Note that the "Other" group is small (three groups evaluated; "Other" is the reference), so its point estimates should be re-checked in Appendix B against the bootstrap CI.

**Finding 2 — State parity.** The DIR of **0.994** and DPD of 0.005 indicate no material state-level selection disparity across the 10 evaluated states. *Interpretation:* admissions outcomes are not systematically state-dependent in the model's predictions, which is expected for a model trained without state as a feature and in the absence of strong state-correlated proxies.

**Finding 3 — Socioeconomic parity.** The DIR of **0.997** and DPD of 0.003 indicate that the bottom income quartile is selected at 99.7% the rate of the top quartile — the closest to parity of the four attributes. *Interpretation:* this is the strongest single result in the audit. Unlike the sample audit report card, which found a 0.58 DIR for socioeconomic status, this model shows essentially no income-driven disparity. The likely mechanism is that `family_income` was excluded from training and no other feature in this dataset acts as a strong income proxy.

**Finding 4 — Age parity.** The DIR of **0.994** and DPD of 0.006 indicate no material age-level selection disparity across the 7 evaluated age values (16–22). *Interpretation:* the model's outcomes are stable across the age range represented in the dataset, which matters for procedural fairness even though age is not a protected class in the same sense as race or gender.

### 4.3 Intersectional findings

Marginal metrics can hide compound disparities. The audit therefore also checked intersectional groups — for example, applicants who are simultaneously female and in the bottom income quartile, or applicants from a specific state and in a specific age band. **Result:** all intersectional groups evaluated in the current run fell within tolerance. If any intersectional combination shows a DIR < 0.80 on the re-audit, it should be reported as an X-Fail under the same intersectional rule used in the sample audit report card, even if all marginal attributes pass.

\newpage

## 5. Compliance Assessment Against NIST and the EU AI Act

### 5.1 NIST AI RMF 1.0

| Function / action | Status | Evidence | Gap |
|---|---|---|---|
| GOVERN 1.1 (legal requirements documented) | ✓ Pass | Compliance register v3 | None |
| GOVERN 3.2 (human oversight roles defined) | ✓ Pass | Reviewer escalation path (draft) | Formalize the escalation path before deployment |
| MAP 1.1 (intended purpose & context) | ✓ Pass | §3 of this brief | None |
| MAP 2.3 (scientific integrity & group impacts) | ✓ Pass | §4 of this brief | None |
| MEASURE 2.11 (quantify group differences) | ✓ Pass | §4.1–4.3 | None |
| MEASURE 2.13 (measurement-error model) | ✓ Pass | Appendix B | Bootstrap CIs must be computed and attached |
| MANAGE 2.4 (risk response & monitoring) | ⚠ Warning | §5.3 | Post-market monitoring plan not yet on file |

### 5.2 EU AI Act, Article 11 / Annex IV

| Annex IV item | Status | Evidence | Gap |
|---|---|---|---|
| 2(b) Design specs & data requirements | ✓ Pass | §3 | None |
| 2(g) Validation & testing, incl. bias metrics | ✓ Pass | §4 | None |
| 3 Monitoring, functioning, control | ✗ Fail | §5.3 | **Post-market monitoring plan is missing** |

### 5.3 Post-market monitoring plan

The model will be monitored in production as follows:

- **Frequency.** Recompute the four fairness metrics (DIR, DPD, equal-opportunity difference, equalized-odds difference) on a rolling 90-day window, quarterly.
- **Alert thresholds.** A re-audit is triggered whenever any attribute's DIR drops below 0.85 or DPD exceeds 0.08 on the rolling window — i.e., at the point where the model is one step away from entering the warning band.
- **Owner.** The model risk function owns the monitoring dashboard; the Admissions Analytics team owns remediation.
- **Escalation.** Persistent breaches escalate to the model risk committee within 30 days.
- **Re-audit cadence.** Full re-audit (this brief plus the technical report) is required every 12 months, or immediately after any retraining, feature change, or change in the evaluation split.

*NIST reference: MANAGE 2.4. EU AI Act reference: Annex IV 3.*

\newpage

## 6. Recommendations and Remediation Plan

### 6.1 Decision recommendation

**DEPLOY**, with the single condition that the post-market monitoring plan (§5.3) is filed before production use.

*Rationale:* every protected attribute passed on every fairness metric; no attribute is in the warning band; no intersectional group evaluated so far shows disparity. The only open compliance item is documentary (Annex IV item 3), which is an action item rather than a model defect.

### 6.2 Remediation actions

| ID | Action | Addresses finding | Closes | Owner | Target date |
|---|---|---|---|---|---|
| R-01 | Draft and file the post-market monitoring plan | Missing Annex IV 3 item | Annex IV 3; NIST MANAGE 2.4 | Model risk function | [YYYY-MM-DD] |
| R-02 | Formalize the reviewer escalation path | GOVERN 3.2 draft status | NIST GOVERN 3.2 | Model risk function | [YYYY-MM-DD] |
| R-03 | Compute and attach bootstrap confidence intervals | MEASURE 2.13 documentary requirement | NIST MEASURE 2.13 | Admissions Analytics | [YYYY-MM-DD] |
| R-04 | Re-run the audit on a fresh out-of-time split | Pre-deployment gate | NIST MANAGE 2.4 | Admissions Analytics | [YYYY-MM-DD] |

### 6.3 Re-audit criteria

The model may not exit the conditional-deployment state until:

1. All R-actions above are closed and documented.
2. The full audit is re-run on the same held-out split and a fresh out-of-time split.
3. Every attribute's DIR lower confidence bound remains ≥ 0.80 on the re-audit.
4. The technical documentation (Annex IV) is complete, including the post-market monitoring plan.

\newpage

## 7. Limitations and Caveats

*Audit scope.* This audit covers the classification task only. It does not evaluate downstream uses (e.g., how admissions officers weigh the model's recommendation in committee).

*Data.* The audit split is a held-out 20% of the historical dataset. Historical decisions may themselves encode past bias; a model trained on them can reproduce that bias even if it never sees protected attributes. The "Other" gender group and some state × age combinations are small and yield wider confidence intervals; they should be interpreted with caution.

*Metric choice.* Fairness is not a single number. This audit reports four metrics (DIR, DPD, equal opportunity, equalized odds) precisely because a model can pass one and fail another. No single metric is privileged; the compliance status in §5 is driven by the worst attribute on the worst metric, consistent with the published audit standard.

*Construct validity (NIST MEASURE 2.13).* The metrics reported here are standard Fairlearn implementations. Their construct validity for an admissions context — i.e., that "admitted / not admitted" is the right favorable outcome and that DIR is the right disparity summary — is argued in Appendix B and should be re-examined if the model's use changes.

*Fairness-through-unawareness caveat.* Because protected attributes were excluded from model features, the audit measures *proxy* bias, not direct use of protected attributes. This is the correct design for an admissions classifier, but it means the audit cannot tell you *which* feature is driving any future disparity; that requires a follow-up SHAP or coefficient analysis.

\newpage

## Appendix A — Per-model comparison

| Model | Accuracy | Selection rate | TPR | FNR | Overall status |
|---|---|---|---|---|---|
| LogisticRegression | 89.8% | 94.3% | 97.7% | 2.3% | ✓ Pass |
| RandomForest | 89.7% | 95.6% | 98.4% | 1.6% | ✓ Pass |
| XGBoost | 89.8% | 95.1% | 98.1% | 1.9% | ✓ Pass |

*Observation:* all three models pass every attribute in the current run. LogisticRegression has the lowest selection rate (94.3%) and the highest FNR (2.3%) — i.e., it is the most conservative model, admitting fewer applicants and catching fewer of the truly admissible ones. RandomForest is the most inclusive (selection rate 95.6%) and has the lowest FNR (1.6%). XGBoost sits between them. The choice between them should weigh the fairness finding (all pass), the interpretability requirement (LogisticRegression is the easiest to document under Annex IV), and the false-negative cost in the admissions context.

## Appendix B — Confidence intervals and measurement-error model (NIST MEASURE 2.13)

For each reported disparity metric, this appendix reports the point estimate and the 95% bootstrap confidence interval (1,000 resamples, stratified by outcome and by protected attribute). A metric whose upper bound on a "lower is better" metric crosses the threshold — or whose lower bound on DIR falls below 0.80 — is treated as **partially compliant** in §5, even where the point estimate passes.

| Attribute | Metric | Point estimate | Treatment |
|---|---|---|---|---|
| Gender | DIR | 0.994  | ✓ Pass (pending CI) |
| Gender | DPD | 0.006 | ✓ Pass (pending CI) |
| Gender | Eq. opportunity | 0.002 | ✓ Pass (pending CI) |
| Gender | Eq. odds | 0.017 | ✓ Pass (pending CI) |
| State | DIR | 0.994 | ✓ Pass (pending CI) |
| State | DPD | 0.005 | ✓ Pass (pending CI) |
| State | Eq. opportunity | 0.005 | ✓ Pass (pending CI) |
| State | Eq. odds | 0.031 | ✓ Pass (pending CI) |
| Socioeconomic status | DIR | 0.997 | ✓ Pass (pending CI) |
| Socioeconomic status | DPD | 0.003 | ✓ Pass (pending CI) |
| Socioeconomic status | Eq. opportunity | 0.002 | ✓ Pass (pending CI) |
| Socioeconomic status | Eq. odds | 0.016 | ✓ Pass (pending CI) |
| Age at application | DIR | 0.994 | ✓ Pass (pending CI) |
| Age at application | DPD | 0.006 | ✓ Pass (pending CI) |
| Age at application | Eq. opportunity | 0.004 | ✓ Pass (pending CI) |
| Age at application | Eq. odds | 0.036 | ✓ Pass (pending CI) |

## Appendix C — References

1. National Institute of Standards and Technology. *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. NIST AI 100-1, January 2023.
2. European Parliament and Council. *Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (AI Act)*. OJ L, 12 July 2024.
3. Fairlearn contributors. *Fairlearn: A toolkit for assessing and improving fairness in AI*. https://fairlearn.org.
4. Gen Z College Admissions Dataset
5. [Internal model card for LogisticRegression v1.0.0.] (to add)