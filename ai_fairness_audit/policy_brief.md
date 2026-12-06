---
title: "Policy Brief: Algorithmic Bias in [MODEL NAME] [VERSION]"
subtitle: "Findings from an independent fairness audit of a college-admissions classifier"
author: "Aparajita Reddy Gunturu and Christine Alawode — American University"
date: "[YYYY-MM-DD]"
classification: "Internal, confidential"
---

\newpage

## Executive Summary

**Bottom line.** An independent audit of **[MODEL NAME] [VERSION]**, a binary
admissions classifier trained on **[N] records** from the [DATASET NAME],
found the model to be **[COMPLIANT / PARTIALLY COMPLIANT / NON-COMPLIANT]**
with the bias-mitigation requirements of NIST AI RMF 1.0 and the EU AI Act.
The overall accuracy is **[ACC]%**, but group-level analysis identified
**[K] attribute(s) outside tolerance** and **[M] in the warning band**.

**The two findings that require action before deployment:**

1. **[FINDING 1 — e.g., "Socioeconomic status: disparate impact ratio 0.58,
   below the 0.80 four-fifths threshold; bottom-quartile applicants admitted
   at 0.58× the rate of top-quartile applicants."]**
2. **[FINDING 2 — e.g., "False-negative-rate gap of 9 percentage points for
   Black applicants relative to the Asian reference group."]**

**Recommendation.** [DEPLOY / DEPLOY WITH CONDITIONS / HOLD]. If
[DEPLOY WITH CONDITIONS / HOLD], the model must complete the remediation
plan in §5 and re-run the audit in §6 before any production use.

\newpage

## 1. Purpose and Scope

This brief communicates the results of an independent fairness audit of
**[MODEL NAME] [VERSION]**, conducted between **[AUDIT START]** and
**[AUDIT END]**. It is written for [decision-makers / the model risk committee /
the compliance function] and is designed to accompany — not replace — the
full technical audit report (**Report ID [BAA-YYYY-NNN]**).

**In scope.**
- The deployed classification task (admit / do not admit).
- Protected attributes audited: **[list — e.g., gender, state,
  socioeconomic status (income quartile), age at application]**.
- The held-out evaluation split (**n = [N_TEST]**), stratified by outcome.

**Out of scope.**
- Fully automated rejection decisions; scholarship or financial-aid
  decisions.
- Any model variants not listed in §3.
- Data collected after **[CUTOFF DATE]**.

## 2. Regulatory Context — Why This Audit Matters Now

Two frameworks jointly govern this model.

**NIST AI Risk Management Framework 1.0** is voluntary but is the de-facto
U.S. baseline. It organizes trustworthiness work into four functions —
*Govern, Map, Measure, Manage* — and treats bias as a characteristic to be
**continuously measured and managed** across the AI lifecycle, not a
one-time gate. The most directly relevant action for this audit is
**MEASURE 2.13**, which requires that bias metrics be accompanied by
measurement-error models demonstrating *construct validity* — i.e., that the
chosen metric actually operationalizes the intended fairness concept. This
brief reports confidence intervals alongside every point estimate for that
reason (§4).

**EU AI Act, Article 11 / Annex IV** imposes legally binding documentation
requirements on high-risk AI systems. Admissions classifiers fall within
Annex III's high-risk list, so compliance is **mandatory** for any EU-facing
deployment. The relevant items are:

- **Annex IV 2(b)** — design specifications and data requirements.
- **Annex IV 2(g)** — validation and testing, *including bias metrics*.
- **Annex IV 3** — post-market monitoring, functioning, and control.

Article 10 separately requires that training, validation, and testing data
be relevant and sufficiently representative, and permits the processing of
special-category data strictly for bias monitoring.

\newpage

## 3. Model and Data — What Was Audited

**Model.** [MODEL NAME] [VERSION], [ARCHITECTURE — e.g., gradient-boosted
decision trees, 500 estimators, depth 6], trained [DATE] on [FRAMEWORK].
Lifecycle stage at audit: pre-deployment validation. Owner: [OWNER].

**Data.** [DATASET NAME] v[VERSION], [N] records, admission cycles
[START]–[END]. Target label: admitted (1) / not admitted (0); favorable
outcome = admitted. Protected attributes were **excluded from model
features** and used only for evaluation — a fairness-through-unawareness
design, which is why any disparity the audit surfaces is attributable to
*proxy* features (GPA, test scores, essay scores, etc.) rather than direct
use of protected attributes.

**Models compared.** The audit evaluated three candidate models on the same
held-out split: Logistic Regression (interpretable baseline), Random Forest
(stable ensemble), and XGBoost (high-performance ensemble). Results for
**[SELECTED MODEL]** are reported in §4; the full per-model comparison is in
Appendix A.

## 4. Findings — Quantitative Fairness Results

All metrics are computed with Fairlearn's `MetricFrame` on the held-out
evaluation split. Thresholds follow the published audit standard: DIR pass
0.80–1.25 (warn ≥ 0.70); DPD pass ≤ 0.10 (warn ≤ 0.20); equal-opportunity
difference pass ≤ 0.05 (warn ≤ 0.10); equalized-odds difference pass ≤ 0.10
(warn ≤ 0.20). **Confidence intervals** for every point estimate are
reported in Appendix B; where the upper bound of a disparity CI crosses the
threshold, the attribute is treated as **partially compliant** even if the
point estimate passes.

### 4.1 Results matrix

| Protected attribute | DIR | DPD | Eq. opportunity | Eq. odds | Status |
|---|---|---|---|---|---|
| Gender | [x.xxx] | [x.xxx] | [x.xxx] | [x.xxx] | [Pass/Warning/Fail] |
| State | [x.xxx] | [x.xxx] | [x.xxx] | [x.xxx] | [Pass/Warning/Fail] |
| Socioeconomic status | [x.xxx] | [x.xxx] | [x.xxx] | [x.xxx] | [Pass/Warning/Fail] |
| Age at application | [x.xxx] | [x.xxx] | [x.xxx] | [x.xxx] | [Pass/Warning/Fail] |

### 4.2 The findings that matter

**[FINDING 1 — repeat the headline from the Executive Summary with the
numbers.]** *Interpretation:* [one paragraph explaining what this number
means in operational terms — e.g., "A DIR of 0.58 means a bottom-quartile
applicant would need to be 1.7× as strong on the non-protected features as a
top-quartile applicant to have the same admission probability."]

**[FINDING 2 — repeat the second headline.]** *Interpretation:* [one
paragraph.]

**[FINDING 3 — the warning-band finding, if any.]** *Interpretation:* [one
paragraph.]

### 4.3 Intersectional findings

Marginal metrics can hide compound disparities. The audit therefore also
checked **intersectional groups** — [e.g., "Black applicants in the bottom
income quartile", "Female applicants from Ohio"]. Result: **[describe — e.g.,
"selection rate falls to 0.39 for Black applicants in the bottom income
quartile, versus 0.58 for the marginal bottom-quartile group — an X-Fail
under the sample report card's intersectional rule."]**

\newpage

## 5. Compliance Assessment Against NIST and the EU AI Act

### 5.1 NIST AI RMF 1.0

| Function / action | Status | Evidence | Gap |
|---|---|---|---|
| GOVERN 1.1 (legal requirements documented) | [Pass/Warning/Fail] | Compliance register v[N] | [none / describe] |
| GOVERN 3.2 (human oversight roles defined) | [Pass/Warning/Fail] | Reviewer escalation path v[N] | [none / describe] |
| MAP 1.1 (intended purpose & context) | [Pass/Warning/Fail] | §3 of this brief | [none / describe] |
| MAP 2.3 (scientific integrity & group impacts) | [Pass/Warning/Fail] | §4 of this brief | [none / describe] |
| MEASURE 2.11 (quantify group differences) | [Pass/Warning/Fail] | §4.1–4.3 | [none / describe] |
| MEASURE 2.13 (measurement-error model) | [Pass/Warning/Fail] | Appendix B | [none / describe] |
| MANAGE 2.4 (risk response & monitoring) | [Pass/Warning/Fail] | §5.3 | [none / describe] |

### 5.2 EU AI Act, Article 11 / Annex IV

| Annex IV item | Status | Evidence | Gap |
|---|---|---|---|
| 2(b) Design specs & data requirements | [Pass/Warning/Fail] | §3 | [none / describe] |
| 2(g) Validation & testing, incl. bias metrics | [Pass/Warning/Fail] | §4 | [none / describe] |
| 3 Monitoring, functioning, control | [Pass/Warning/Fail] | §5.3 | [none / describe] |

### 5.3 Post-market monitoring plan

[One paragraph describing how the model will be monitored in production:
frequency of fairness re-runs, the alert thresholds at which a re-audit is
triggered, the owner of the monitoring dashboard, and the escalation path
to the model risk committee.] *NIST reference: MANAGE 2.4. EU AI Act
reference: Annex IV 3.*

\newpage

## 6. Recommendations and Remediation Plan

### 6.1 Decision recommendation

**[DEPLOY / DEPLOY WITH CONDITIONS / HOLD]** as of [DATE].

*Rationale (one paragraph):* [state explicitly which attributes are
compliant, which are in warning, and which fail — and why that combination
does or does not permit deployment.]

### 6.2 Remediation actions

Each action is mapped to the finding it addresses and to the NIST / EU
action it closes. Target dates are proposed, not fixed.

| ID | Action | Addresses finding | Closes | Owner | Target date |
|---|---|---|---|---|---|
| R-01 | [e.g., Retrain with reweighing (`ExponentiatedGradient`) to lift DIR above 0.80] | [FINDING 1] | NIST MEASURE 2.11; Annex IV 2(g) | [Owner] | [YYYY-MM-DD] |
| R-02 | [e.g., Threshold optimization for equalized odds on the race attribute] | [FINDING 2] | NIST MEASURE 2.11; Annex IV 2(g) | [Owner] | [YYYY-MM-DD] |
| R-03 | [e.g., Draft and file the post-market monitoring plan] | [no post-market plan on file] | Annex IV 3; NIST MANAGE 2.4 | [Owner] | [YYYY-MM-DD] |
| R-04 | [e.g., Intersectional audit of the model on the bottom-income × race cohort] | [FINDING 3] | NIST MEASURE 2.11 | [Owner] | [YYYY-MM-DD] |

### 6.3 Re-audit criteria

The model may not exit the [HOLD / CONDITIONAL DEPLOYMENT] state until:

1. All R-actions above are closed and documented.
2. The full audit is re-run on the same held-out split and a fresh
   out-of-time split.
3. Every previously failing attribute has a DIR ≥ 0.80 **with the lower
   bound of its 95% confidence interval also ≥ 0.80**.
4. The technical documentation (Annex IV) is complete, including the
   post-market monitoring plan.

\newpage

## 7. Limitations and Caveats

*Audit scope.* This audit covers the classification task only. It does not
evaluate downstream uses (e.g., how admissions officers weigh the model's
recommendation in committee).

*Data.* The audit split is a held-out 20% of the historical dataset.
Historical decisions may themselves encode past bias; a model trained on
them can reproduce that bias even if it never sees protected attributes.
Small intersectional groups (e.g., non-binary applicants, some state ×
income combinations) yield wide confidence intervals and should be
interpreted with caution.

*Metric choice.* Fairness is not a single number. This audit reports four
metrics (DIR, DPD, equal opportunity, equalized odds) precisely because a
model can pass one and fail another. No single metric is privileged; the
compliance status in §5 is driven by the worst attribute on the worst
metric, consistent with the published audit standard.

*Construct validity (NIST MEASURE 2.13).* The metrics reported here are
standard Fairlearn implementations. Their construct validity for an
admissions context — i.e., that "admitted / not admitted" is the right
favorable outcome and that DIR is the right disparity summary — is argued
in Appendix B and should be re-examined if the model's use changes.

\newpage

## Appendix A — Per-model comparison

| Model | Accuracy | Selection rate | TPR | FNR | Overall status |
|---|---|---|---|---|---|
| Logistic Regression | [x.xx] | [x.xx] | [x.xx] | [x.xx] | [status] |
| Random Forest | [x.xx] | [x.xx] | [x.xx] | [x.xx] | [status] |
| XGBoost | [x.xx] | [x.xx] | [x.xx] | [x.xx] | [status] |

## Appendix B — Confidence intervals and measurement-error model (NIST MEASURE 2.13)

For each reported disparity metric, this appendix reports the point
estimate and the 95% bootstrap confidence interval (1,000 resamples,
stratified by outcome and by protected attribute). A metric whose upper
bound on a "lower is better" metric crosses the threshold — or whose lower
bound on DIR falls below 0.80 — is treated as **partially compliant** in §5,
even where the point estimate passes.

| Attribute | Metric | Point estimate | 95% CI | Treatment |
|---|---|---|---|---|
| [attr] | DIR | [x.xxx] | [x.xxx, x.xxx] | [pass / partial / fail] |
| [attr] | DPD | [x.xxx] | [x.xxx, x.xxx] | [pass / partial / fail] |
| [attr] | Eq. opportunity | [x.xxx] | [x.xxx, x.xxx] | [pass / partial / fail] |
| [attr] | Eq. odds | [x.xxx] | [x.xxx, x.xxx] | [pass / partial / fail] |

*Measurement-error notes.* [One paragraph: describe the bootstrap
procedure, the resampling unit (individual applicant), the seed, and any
groups excluded from CI computation because of small sample sizes.]

## Appendix C — References

1. National Institute of Standards and Technology. *Artificial Intelligence
   Risk Management Framework (AI RMF 1.0)*. NIST AI 100-1, January 2023.
2. European Parliament and Council. *Regulation (EU) 2024/1689 laying down
   harmonised rules on artificial intelligence (AI Act)*. OJ L, 12 July 2024.
3. Fairlearn contributors. *Fairlearn: A toolkit for assessing and improving
   fairness in AI*. https://fairlearn.org.
4. [Other references — dataset provenance, internal model card, etc.]