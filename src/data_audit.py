
import hashlib
import json

from medmnist import BloodMNIST

from config import DATA_DIR, IMG_SIZE, REPORT_DIR

REPORT_PATH = REPORT_DIR / "dataset_report.json"
EXCLUSION_PATH = REPORT_DIR / "test_exclusion_indices.json"

# Counts recorded in Stage 3. This step fails if recomputation disagrees.
EXPECTED_OVERLAPS = {"train_val": 3, "train_test": 5, "val_test": 1}
KNOWN_CONFLICT = {"a_index": 1018, "b_index": 3126, "a_label": 1, "b_label": 6}


def _digest(img):
    return hashlib.md5(img.tobytes()).hexdigest()


def load_split(split):
    return BloodMNIST(split=split, root=str(DATA_DIR), size=IMG_SIZE, download=True)


def find_overlaps(a, b):
    """
    One record per image in b that matches the first image in a with the same pixels.
    This mirrors the Stage 3 Cell 6 logic so the counts are directly comparable.
    """
    first_index = {}
    for i, img in enumerate(a.imgs):
        first_index.setdefault(_digest(img), i)

    pairs = []
    for j, img in enumerate(b.imgs):
        i = first_index.get(_digest(img))
        if i is not None:
            pairs.append({
                "a_index": i,
                "b_index": j,
                "a_label": int(a.labels[i][0]),
                "b_label": int(b.labels[j][0]),
            })
    return pairs


def audit():
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    overlaps = {
        "train_val": find_overlaps(train, val),
        "train_test": find_overlaps(train, test),
        "val_test": find_overlaps(val, test),
    }

    counts = {k: len(v) for k, v in overlaps.items()}
    print("Overlap counts:", counts)
    assert counts == EXPECTED_OVERLAPS, f"recomputed {counts}, expected {EXPECTED_OVERLAPS}"

    conflicts = {
        k: [p for p in v if p["a_label"] != p["b_label"]] for k, v in overlaps.items()
    }
    conflict_counts = {k: len(v) for k, v in conflicts.items()}
    print("Label conflicts:", conflict_counts)

    # The only conflict we accepted in Stage 3 is the train-test pair below.
    assert conflict_counts == {"train_val": 0, "train_test": 1, "val_test": 0}
    assert conflicts["train_test"] == [KNOWN_CONFLICT], conflicts["train_test"]

    # Sensitivity exclusion: every test image that is an exact copy of a training image.
    exclusion = sorted({p["b_index"] for p in overlaps["train_test"]})
    assert len(exclusion) == 5, exclusion
    assert KNOWN_CONFLICT["b_index"] in exclusion, "conflicting test image must be excluded"
    print("Test indices to exclude in the sensitivity run:", exclusion)

    exclusion_record = {
        "description": (
            "Test indices whose pixels exactly match a training image. "
            "Used only for the Stage 9 sensitivity evaluation. The official test set "
            "is still evaluated in full."
        ),
        "source": "exact MD5 match of raw 64x64 pixel bytes, train vs test",
        "test_indices": exclusion,
        "matched_pairs": overlaps["train_test"],
    }
    EXCLUSION_PATH.write_text(json.dumps(exclusion_record, indent=2))
    print("Wrote", EXCLUSION_PATH)

    # Add the audit to the dataset report without touching the existing fields.
    report = json.loads(REPORT_PATH.read_text())
    report["overlap_details"] = overlaps
    report["label_conflicts"] = {
        "pairs": conflicts["train_test"],
        "note": (
            "Training index 1018 (eosinophil) and test index 3126 (neutrophil) have "
            "identical pixels but different labels. Both labels are retained as "
            "published. The official splits are unchanged."
        ),
    }
    report["stage9_evaluation_variants"] = {
        "full_test": "official test set",
        "test_excluding_train_overlap": f"official test set minus {len(exclusion)} indices in {EXCLUSION_PATH.name}",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print("Updated", REPORT_PATH)


if __name__ == "__main__":
    audit()