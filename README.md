# MCR-RASE

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24657993.svg)](https://doi.org/10.5281/zenodo.24657993)

MCR-RASE (Mechanism-Conditioned Routing and Reliability-Aware Sarcasm Ensemble) is a research implementation of expert routing and score aggregation for sarcasm detection. The v1.0.0 candidate runs offline on supplied mechanism scores, reliability profiles and recorded expert scores.

Given six mechanism relevance scores, the controller routes to the owners of the two highest-ranked mechanisms and fills the three-expert panel by reliability. It combines mechanism-conditioned reliability and expert confidence to weight the usable strengths, then applies the fixed threshold of 0.5. The global profile provides the fallback when mechanism evidence is zero.

Signed Recentering Correction (SRC) estimates each expert's shift from the difference between the target of 0.5 and its median valid non-abstaining calibration strength. The fitted shifts act on strengths before fusion. Budgeted SRC (B-SRC) scales the mean of the six expert shifts while preserving their differences from that mean. With a gate of 1, B-SRC returns the original SRC shifts.

## Install and test

Use Python 3.10 or later. The code uses the Python standard library. From the repository root in Windows PowerShell, create a virtual environment and run the checks.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B selfcheck.py
~~~

## Route and fuse a synthetic example

Run the following in Python from the repository root.

~~~python
from mcr_rase import PanelController
from mcr_rase.schema import MCR_AGENT_NAMES, MECHANISM_NAMES

global_profile = dict(zip(MCR_AGENT_NAMES, (0.80, 0.82, 0.91, 0.83, 0.89, 0.80)))
mechanism_profile = {
    agent: dict.fromkeys(MECHANISM_NAMES, score)
    for agent, score in global_profile.items()
}
mechanism_scores = dict(zip(MECHANISM_NAMES, (0.99, 0.81, 0.29, 0.27, 0.38, 0.20)))

controller = PanelController()
panel, reliability, routing = controller.route(
    mechanism_scores, global_profile, mechanism_profile
)
outputs = {
    agent: {"status": "valid", "strength": 0.60, "confidence": 0.70, "abstain": False}
    for agent in panel
}
result, weights, used_fallback, panel_stats = controller.fuse(
    panel, reliability, outputs
)
print(result["predicted_label"], round(result["confidence"], 2))
# 1 0.6
~~~

- Routing input uses a mechanism-name-to-score mapping and two precomputed profiles indexed by expert. Each expert has a global reliability and a reliability for each of the six mechanisms. Supply scores and reliabilities in [0, 1]. The output is the ordered panel, each expert's conditional reliability and routing diagnostics.
- Fusion input uses the ordered panel, reliability mapping and expert-name-to-output mapping. Each valid response has a status, strength, confidence and abstention flag. An explicit abstention requires zero strength, zero confidence and an abstention reason from the schema. Fusion returns the decision and fused score, effective weights, a fallback flag and panel diagnostics. The decision and score are null when the result is invalid.
- For SRC, use `fit_bias_shifts(path)` with authorized calibration JSONL. Each line is a JSON object with an `all_agent_outputs` mapping in the format above. The function reads the expert strengths without using reference labels. Pass the returned offsets to `PanelController(offsets=offsets)`.
- For B-SRC, pass the complete six-expert offset mapping and aligned Native and SRC calibration fused-score vectors to `budgeted_shifts(offsets, native_scores, src_scores)`. It returns the adjusted offsets, mean signed score change, its absolute magnitude and the gate. Supply the adjusted offsets to the same controller.

## Statistical recalculation

The standalone `recalculate.py` tool verifies weighted ALL results, exact McNemar p-values and Holm decisions from authorized summary input. It prints the applicable group-level ALL results and the significant comparison identifiers. The v1.0.0 package contains no study summary. Use an author-authorized summary JSON outside the repository and pass its path to the tool.

~~~powershell
.\.venv\Scripts\python.exe -B recalculate.py "path\to\authorized_summary_input.json"
~~~

The summary is a JSON object with three arrays.

| Array | Required fields |
| --- | --- |
| `units` | 48 rows with `Backbone`, `Architecture`, `Test_N`, and the `Native_Macro_F1`, `SRC_Macro_F1` and `B_SRC_Macro_F1` fields |
| `expected_ALL` | Six group rows with `Backbone`, `Architecture`, `Native_ALL`, `SRC_ALL` and `B_SRC_ALL` |
| `paired` | 32 rows with `Test_ID`, discordant counts `b` and `c`, `Raw_P`, `p_holm` and the `significant` decision |

Macro-F1 inputs use the 0–1 scale. Use `NOT_APPLICABLE` for an inapplicable group arm and keep its unit results empty or `NOT_APPLICABLE`. Use `YES` and `NO` for significance.

## Reproduction scope and citation

The package reproduces the controller, score corrections and the implemented summary-statistics calculations given the required inputs. It contains no original LLM prediction-generation workflow or study inputs. `SOURCE_LINEAGE.csv` records source filenames, extracted definitions and SHA-256 fingerprints.

## Citation

If you use the MCR-RASE software, please cite the archived release:

Shen, Z., & Zhu, X. (2026). *MCR-RASE: Mechanism-Conditioned Routing and Reliability-Aware Sarcasm Ensemble* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24657993

For the associated methodological study, please cite:

Shen, Z., & Zhu, X. *Propagation of Expert-Score Offsets in Multi-Agent LLM Aggregation: Label-Free Recentering and Empirical Boundaries*. Manuscript.

See `CITATION.cff` for machine-readable software citation metadata.

This repository is distributed under the MIT License (see `LICENSE`). The v1.0.0 release contains the core implementation, tests, and documentation; study-level summary inputs and original prediction records are not included.
