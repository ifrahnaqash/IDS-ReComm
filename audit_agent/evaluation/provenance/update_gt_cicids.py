"""Update CIC-IDS2017 redundancy_cols in the frozen ground truth after
full-data duplicate verification."""
import json
from pathlib import Path

gt_path = Path("ground_truth_configs.json")
gt = json.load(open(gt_path))

# 6 duplicates confirmed genuine on full 2.8M rows (5 exact + 1 float-identical) 
# The six columns confirmed on all 2,830,743 rows of the MachineLearningCVE
# release. ' Subflow Fwd Bytes' was listed here previously and is NOT confirmed:
# one row differs by a genuine ~30000 value, not by float precision.
# ' ECE Flag Count' is likewise rejected, on three rows differing 1 against 0.
# Both reproduce from confirm_duplicates.py. Running this script must leave
# ground_truth_configs.json unchanged; if it does not, something upstream moved.
CONFIRMED_REDUNDANCY = [
    "Subflow Fwd Packets",
    " Subflow Bwd Packets",
    " SYN Flag Count",
    " CWE Flag Count",
    " Fwd Header Length.1",
    " Avg Fwd Segment Size",
]

c = gt["datasets"]["CIC-IDS2017"]
c["redundancy_cols"] = sorted(CONFIRMED_REDUNDANCY)
c["leakage_cols"] = []          # unchanged: no leakage in CIC-IDS2017
c["preference_cols"] = []
# DROP_COLS = leakage + redundancy (the full set to remove)
c["DROP_COLS"] = sorted(set(c["leakage_cols"]) | set(c["redundancy_cols"]))

gt["_meta"]["cicids2017_note"] = (
    "redundancy_cols expanded from the initial manual audit's single column "
    "(' Fwd Header Length.1') to 7 columns after the automated agent flagged "
    "candidates that were then confirmed identical on the full 2,830,743 rows. "
    "Includes two documented CICFlowMeter flag-assignment duplicates "
    "(SYN Flag Count == Fwd PSH Flags; CWE Flag Count == Fwd URG Flags) and two "
    "float-precision-identical pairs (differ by <1e-6 relative tolerance on a "
    "single row). ' ECE Flag Count' was NOT included: it differs from "
    "' RST Flag Count' on 3 rows by a genuine discrete value (1 vs 0)."
)

json.dump(gt, open(gt_path, "w"), indent=2)
print("Updated CIC-IDS2017 ground truth:")
print(json.dumps(c, indent=2))
