"""Join the clinical records with the quality annotations of the recordings.

Participants annotated in both campaigns have two rows, one per campaign. The
analysis keeps a single row per patient after applying the quality filter.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fselect.config import DATASET, DIAGNOSIS, ECHOCARDIOGRAM, PATIENT_ID, PREDICTORS, QUALITY


def quality_flag(comment):
    """Standardise the annotator's free-text comment on recording quality."""
    text = "" if pd.isna(comment) else str(comment).strip().upper()
    if "TRASH" in text:
        return "TRASH"
    return "CLEAN" if text in ("", "GOOD EXAMPLE") else "DOUBTS"


def build(records_path, cc2_path, cc3_path):
    records = pd.read_excel(records_path, sheet_name="spss")
    records = records[[PATIENT_ID, *PREDICTORS, DIAGNOSIS, ECHOCARDIOGRAM]]
    cc2 = pd.read_excel(cc2_path)
    cc3 = pd.read_excel(cc3_path)

    cc2_quality = pd.DataFrame(
        {PATIENT_ID: cc2["Patient_ID"], QUALITY: cc2["DOUBTS"].map(quality_flag)}
    )
    # CC3 uses its own identifiers; CC2 holds the correspondence (0: no link).
    links = cc2.loc[cc2["Patient_ID_in_CC3"] != 0, ["Patient_ID", "Patient_ID_in_CC3"]]
    linked = cc3.merge(links, left_on="Patient", right_on="Patient_ID_in_CC3")
    cc3_quality = pd.DataFrame(
        {PATIENT_ID: linked["Patient_ID"], QUALITY: linked["DOUBTS"].map(quality_flag)}
    )

    first = records.merge(cc2_quality, on=PATIENT_ID, how="left", validate="one_to_one")
    first[QUALITY] = first[QUALITY].fillna("NONE")
    second = records.merge(cc3_quality, on=PATIENT_ID, how="inner", validate="one_to_one")
    return pd.concat([first, second], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", help="clinical records (Excel, sheet 'spss')")
    parser.add_argument("cc2", help="annotations of campaign CC2 (Excel)")
    parser.add_argument("cc3", help="annotations of campaign CC3 (Excel)")
    args = parser.parse_args()

    dataset = build(args.records, args.cc2, args.cc3)
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(DATASET, index=False)
    print(f"{len(dataset)} rows, {dataset[PATIENT_ID].nunique()} patients -> {DATASET}")


if __name__ == "__main__":
    main()
