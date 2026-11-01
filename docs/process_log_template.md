# Weekly process log – template

Copy this block each week into your Project Process Portfolio. Write it in your own words;
short, honest entries beat long polished ones.

---

## Week of: ____

**Planned this week** (from the plan):
-

**Done** (link to commits / result folders / files):
-

**Decisions made and why** (also add to the decision log):
-

**Problems / surprises and what I did about them:**
-

**What I learned** (technical or about the process):
-

**Supervisor contact / feedback:**
-

**Ethics / admin:**
-

**Next week:**
-

**Hours spent:** __

---

### Example (1 Nov 2026)

**Done:** Reviewed my proposal against the assessment table. Fixed the train/val/test allocation from
the official VisA `1cls.csv` (seed 42): 2,891 train / 723 val / 802 test. Set up the code
repository with the three models, metrics and demo app, and tested it end to end on synthetic data.

**Decisions:** Implement methods directly in PyTorch instead of anomalib, so all three share
preprocessing, thresholding and timing. No centre crop, to avoid cutting edge defects.

**Problems:** The consistency check between the demo app and the evaluation failed during the smoke
test. The cause was that model construction wasn't seeded, so random test weights differed between
runs. I fixed it by seeding model construction, and the check now passes. This shows why the
consistency check is worth having.

**AI use:** Used Claude to draft the pipeline code and review the proposal (declared in the AI declaration).
