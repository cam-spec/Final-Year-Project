# Project status, proposal review and plan to the midpoint

*Status as of 1 November 2026.*

## 1. Assessment overview (from Moodle)

| # | Component | Weight | Deadline | Status |
|---|---|---|---|---|
| 1 | Project proposal and plan | 10% | 11 Oct 2026 | Submitted? **Confirm, and record any supervisor feedback** |
| 2 | Process portfolio, evaluation and reflection | 30% | Regular submissions, final 11 May 2027 | Ongoing. **Biggest single component: log weekly** |
| 3 | Ethics forms | – | Monthly, around the 18th | Next: **November ethics application (around 18 Nov)**, then notify supervisor |
| 4 | Mid-point project review | 15% | Submit **11 Dec**, present **14–16 Dec** | Not started |
| 5 | Final artefact and technical document | 30% | 11 May 2027 | Pipeline code done (this repo) |
| 6 | Communication and defence | 10% | 17–19 May 2027 | – |
| 7 | Showcase student bio | 2.5% | Feb 2027 (TBC) | – |
| 8 | Showcase academic poster | 2.5% | 11 May 2027 | – |

**Still needed:** the *Grading Rubric* page and the *Mid Point Submission* brief from Moodle, because
the midpoint document should follow their exact headings.

## 2. Proposal review: problems to fix in the midpoint document

The plan and methodology are solid: clear data protocol, leakage controls, a threshold rule fixed
on normal validation data, and an honest scope. These are the problems:

1. **The title page still has the old project.** It reads *"Explainable Machine Learning for 30-Day
   Hospital Readmission Risk Prediction and Stratification"* and is dated 27/09/2026, while the
   content is the PCB project. If it was submitted like this, mention it to your supervisor and
   make sure every later document uses the PCB title.
2. **The Background section is a copy of the Objectives section, word for word.** There is no real
   background yet. The midpoint needs the actual context: what manual inspection and automated
   optical inspection (AOI) are, why defect examples are rare and varied, why normal-only learning
   suits that, and where PCBs fit in.
3. **There is no reference list.** The document cites Defard (2020), Roth (2022) and Wang (2021) in
   the text but has no bibliography, and it never cites the VisA paper itself (Zou et al., 2022,
   ECCV), which the CC BY 4.0 licence requires.
4. **The State of the Art is thin.** Three papers is a starting point, not a literature review. Add:
   * MVTec AD (Bergmann et al., 2019), the benchmark that defined the field.
   * The PRO metric (Bergmann et al.), since you report AUPRO.
   * Supervised PCB defect detection (HRIPCB, DeepPCB and the PCB papers already in your OneDrive).
     These show why labelled-defect approaches struggle with unseen defects.
   * Newer methods such as reverse distillation, EfficientAD and SimpleNet, together with a sentence
     explaining why you chose the three you did: three distinct paradigms, well documented, and
     feasible on a CPU.
5. **The naming is inconsistent: STPM vs STFPM.** The method is STFPM (Student–Teacher *Feature*
   Pyramid Matching). Use that everywhere.
6. **Sharpen the research question with sub-questions.** As written it is broad. Suggested:
   * RQ1: How do PaDiM, PatchCore and STFPM compare in image-level defect detection on VisA PCB1–4?
   * RQ2: How accurately do they localise defects (pixel AUROC, AUPRO)?
   * RQ3: What are the computational costs (fit time, latency, memory) on a CPU-only laptop, and how
     do they trade off against accuracy?

   RQ3 is your distinctive angle. Most published comparisons assume a GPU.
7. **Precision and F1 depend on the test set's ~50/50 class balance.** Real production lines have far
   fewer defects, so precision would be much lower there. Say this explicitly in the evaluation
   section, and lean on false-alarm rate and missed-defect rate, which do not depend on that balance.

## 3. What has been built (1 Nov 2026)

| Item | Status | Evidence |
|---|---|---|
| Repository structure, config, requirements | Done | `README.md`, `configs/default.yaml` |
| Split-CSV parser checked against the **official** VisA `1cls.csv` | Done | PCB counts match the proposal: 3,614 / 402 / 400 |
| **Fixed splits** (seed 42): train 2,891 · val 723 · test 802 (402 normal, 400 defective) | Done | `splits/` |
| Dataset audit tool (readability, mask alignment, duplicates, leakage, defect types) | Built and tested | Must be run on the real data on your laptop |
| PaDiM, PatchCore, STFPM (own PyTorch implementations) | Built and smoke-tested | |
| Metrics incl. AUPRO@30%, unit-tested against known answers | Done | `tests/` |
| Experiment runner (threshold, metrics, timing, RAM, figures, saved models) | Done | |
| Streamlit app using the same inference code, with an automatic consistency check | Done | `scripts/check_consistency.py` |
| Results on real VisA data | **Not yet**, needs your laptop | – |

Caveat: the smoke tests used random backbone weights on synthetic data, so they prove only that the
code runs and is internally consistent. **No real results exist yet.**

## 4. Plan to the midpoint (11 Dec)

| Week | Work | Output |
|---|---|---|
| 2–8 Nov | Set up laptop env, copy data, run tests, **audit**, commit to private GitHub. Pilot **PaDiM pcb1**. Read through `padim.py` until you can explain every line. | `audit/` evidence, first real results |
| 9–15 Nov | Pilot **PatchCore** and **STFPM** on pcb1. Record time/RAM. Decide final scope (decision log below). Start the lit review: 10–15 sources. | pilot comparison table |
| 16–22 Nov | **Ethics November submission**. Run `--model all --category all --tag final` (can run overnight). Read `patchcore.py` and `stfpm.py` properly. | complete results set |
| 23–29 Nov | Write the midpoint document: background, lit review, data audit, methodology, pilot/initial results, decisions, risks, revised plan. | draft |
| 30 Nov–6 Dec | Supervisor feedback on the draft, failure-case analysis (missed defects, false alarms), slides with live demo. | near-final doc and slides |
| 7–11 Dec | Final checks, **submit 11 Dec**, rehearse. Present 14–16 Dec. | submitted |

This puts you ahead of the proposal timeline, which only aimed for pilot results by December. That's
good, and it frees January–March for deeper analysis. Strong extension options after the midpoint,
with supervisor agreement:

* Per defect-type analysis, using `image_anno.csv`.
* Image resolution vs accuracy vs latency (fits RQ3).
* Robustness to lighting or blur.
* Threshold choice vs operating cost.

## 5. Decision log (keep adding to it; this is portfolio evidence)

| Date | Decision | Reason | Alternatives considered |
|---|---|---|---|
| 1 Nov 2026 | Implement the three methods directly in PyTorch rather than using anomalib | Identical preprocessing, thresholds and timing across methods. Full understanding for the defence. No heavy framework on a CPU laptop. | anomalib (well tested, but adds abstraction and dependency churn) |
| 1 Nov 2026 | Resize to 256×256, no centre crop | Cropping can remove defects near board edges | 256 resize + 224 crop (common in papers) |
| 1 Nov 2026 | Model settings = published defaults, frozen before seeing test results | Avoid tuning on the test set. Changes allowed only for time or memory reasons. | Tuning on test (invalid). There are no defective validation images to tune with. |
| 1 Nov 2026 | Threshold = 95th percentile of normal validation scores | From the proposal. Uses no test labels. | Optimal-F1 threshold (needs defect labels, which would leak) |
| | *(pilot scope decision goes here)* | | |

## 6. Things you must do yourself

* **AI declaration.** The pipeline code in this repository was written with Claude (AI). NCI's AI
  declaration (your OneDrive has an *AI Declaration* folder) must state this accurately. Check the
  module's AI-use rules with your supervisor, and tell them how you used AI. Being open about it
  protects you.
* **Own the code before the defence.** 10% of the module is a defence where you'll be questioned on
  decisions. Read each model file, run it step by step, and be able to explain Mahalanobis distance,
  coreset selection and student–teacher training without notes.
* **Write the portfolio entries in your own words.** `docs/process_log_template.md` gives the
  structure.
* **Selling it later.** VisA is CC BY 4.0, so commercial use is allowed with attribution, but a
  benchmark comparison is not a product. A sellable version needs a customer's own boards, their
  camera setup and line integration. Check NCI's IP policy for student projects first. Keep this
  separate from the academic deliverable.
