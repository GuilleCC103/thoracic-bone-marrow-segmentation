"""
Cohort summary of the segmentation metrics (Table 2 of the article): mean, sample
standard deviation and 95 % bootstrap confidence interval of the mean.

As in the article, the 10 development patients (expert masks in the subfolder
Ground_truth/OLD), who were used to select the extraction method and to design the
refinements, are excluded: 15 patients with all the bones and 60 with the vertebrae.
With --include-development, they are kept (25 and 70 patients).

Run it after the three metric scripts, from the folder that contains metrics/:

    python metrics/table2_summary.py

Inputs (written by the metric scripts):
  - All bones: results_all_bones/metrics_results.txt (metrics_all_bones.py).
  - Vertebrae: the rows of the group "vertebrae" in
    results_by_bone_group/metrics_per_patient_and_bone_group.csv
    (metrics_by_bone_group.py), together with
    vertebrae_dataset/results_vertebrae/vertebrae_metrics_per_patient.csv
    (metrics_vertebrae.py).

Method:
  - Dice, Jaccard, PPV and sensitivity are computed from the integer voxel
    counts (TP, FP, FN) of each patient; HD95 is taken as written by the metric
    scripts.
  - Mean and sample standard deviation (ddof = 1) over the patients.
  - 95 % confidence interval of the mean: nonparametric bootstrap over patients,
    B = 10,000 resamples, percentile method (2.5th and 97.5th percentiles of the
    resampled means). Within each patient set, the same resamples are used for
    all the metrics.
  - Resampling is reproducible: the patients are put in a fixed order (a
    permutation of the sorted identifiers of all the patients, development
    patients included, drawn with seed 2026) and the resample indices are drawn
    with numpy.random.default_rng(2026).

Outputs, in results_table2/:
  - table2_summary.csv: full-precision values.
  - table2_summary.txt: the values formatted as in the article.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

SEED = 2026
N_BOOTSTRAP = 10_000
DEVELOPMENT_SUBFOLDER = "OLD"  # subfolder of Ground_truth/ with the expert masks of the development patients
METRICS = ["dice", "jaccard", "h95", "ppv", "sensitivity"]
LABELS = {"dice": "Dice", "jaccard": "Jaccard", "h95": "HD95 (mm)", "ppv": "PPV", "sensitivity": "Sensitivity"}
DECIMALS = {"dice": 3, "jaccard": 3, "h95": 1, "ppv": 3, "sensitivity": 3}


def overlap_from_counts(tp, fp, fn):
    tp, fp, fn = float(tp), float(fp), float(fn)
    return {
        "dice": 2 * tp / (2 * tp + fp + fn),
        "jaccard": tp / (tp + fp + fn),
        "ppv": tp / (tp + fp),
        "sensitivity": tp / (tp + fn),
    }


def block_value(block, label, where):
    match = re.search(rf"^{label}:\s*([-+\d.eE]+|nan)", block, flags=re.M)
    if not match:
        raise ValueError(f"'{label}' not found for {where}")
    return float(match.group(1))


def read_all_bones(path):
    """Per-patient blocks of metrics_results.txt."""
    text = path.read_text(encoding="utf-8")
    section = text.split("METRICS OF EVERY PATIENT", 1)[-1]
    patients = {}
    for block in section.split("--------------------------------------------"):
        patient = re.search(r"^Patient:\s*(\S+)", block, flags=re.M)
        if not patient:
            continue
        pid = patient.group(1)
        where = f"patient {pid} in {path.name}"
        row = overlap_from_counts(*(block_value(block, label, where) for label in ("TP", "FP", "FN")))
        row["h95"] = block_value(block, "H95", where)
        if pid in patients:
            raise ValueError(f"{path.name}: patient {pid} appears twice")
        patients[pid] = row
    if not patients:
        raise ValueError(f"No patients found in {path}")
    return patients


def read_csv_rows(path, keep):
    patients = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not keep(row):
                continue
            values = overlap_from_counts(row["tp"], row["fp"], row["fn"])
            values["h95"] = float(row["h95_mm"])
            if row["patient"] in patients:
                raise ValueError(f"{path.name}: patient {row['patient']} appears twice")
            patients[row["patient"]] = values
    if not patients:
        raise ValueError(f"No patients found in {path}")
    return patients


def read_development_patients(path):
    """Patients whose expert mask is in the development subfolder."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        patients = {row["patient"] for row in csv.DictReader(f) if row["gt_group"] == DEVELOPMENT_SUBFOLDER}
    if not patients:
        raise ValueError(f"No patients of the subfolder {DEVELOPMENT_SUBFOLDER} in {path}; "
                         "use --include-development to summarise all the patients")
    return patients


def fixed_order(all_ids):
    """Rank of every patient in a fixed random permutation (seed SEED) of the sorted identifiers."""
    numeric = all(i.isdigit() for i in all_ids)
    ids = sorted(all_ids, key=int if numeric else str)
    permutation = np.random.default_rng(SEED).permutation(len(ids))
    return {ids[index]: rank for rank, index in enumerate(permutation)}


def summarise(patients, order):
    ids = sorted(patients, key=lambda i: order[i])
    n = len(ids)
    resamples = np.random.default_rng(SEED).integers(0, n, size=(N_BOOTSTRAP, n))
    rows = []
    for metric in METRICS:
        x = np.array([patients[i][metric] for i in ids], dtype=float)
        if np.isnan(x).any():
            raise ValueError(f"{metric}: {int(np.isnan(x).sum())} patients without a value")
        means = x[resamples].mean(axis=1)
        rows.append({
            "metric": metric, "n": n, "mean": x.mean(), "sd": x.std(ddof=1),
            "ci95_low": np.percentile(means, 2.5), "ci95_high": np.percentile(means, 97.5),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Mean, SD and bootstrap 95 % CI of the metrics of Table 2")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="folder that contains the results of the metric scripts (default: parent of metrics/)")
    parser.add_argument("--all-bones", type=Path, help="metrics_results.txt (default: in <root>/results_all_bones)")
    parser.add_argument("--by-group", type=Path,
                        help="metrics_per_patient_and_bone_group.csv (default: in <root>/results_by_bone_group)")
    parser.add_argument("--vertebrae", type=Path,
                        help="vertebrae_metrics_per_patient.csv (default: in <root>/vertebrae_dataset/results_vertebrae)")
    parser.add_argument("--include-development", action="store_true",
                        help="keep the development patients (default: excluded, as in Table 2 of the article)")
    parser.add_argument("--output", type=Path, help="output folder (default: <root>/results_table2)")
    args = parser.parse_args()
    root = args.root

    all_bones = read_all_bones(args.all_bones or root / "results_all_bones" / "metrics_results.txt")
    by_group = args.by_group or root / "results_by_bone_group" / "metrics_per_patient_and_bone_group.csv"
    vertebrae_group = read_csv_rows(by_group, keep=lambda r: r["bone_group"] == "vertebrae")
    vertebrae_only = read_csv_rows(
        args.vertebrae or root / "vertebrae_dataset" / "results_vertebrae" / "vertebrae_metrics_per_patient.csv",
        keep=lambda r: r["bone"] == "vertebrae")
    if set(vertebrae_group) != set(all_bones):
        raise ValueError("The patients of the group 'vertebrae' differ from those of the all-bones results")
    shared = set(vertebrae_group) & set(vertebrae_only)
    if shared:
        raise ValueError(f"{len(shared)} patients appear in both vertebrae result files")
    vertebrae = {**vertebrae_group, **vertebrae_only}

    order = fixed_order(set(all_bones) | set(vertebrae))
    if not args.include_development:
        development = read_development_patients(by_group)
        all_bones = {pid: values for pid, values in all_bones.items() if pid not in development}
        vertebrae = {pid: values for pid, values in vertebrae.items() if pid not in development}
    sets = [("All bones", all_bones), ("Vertebrae", vertebrae)]

    out_dir = args.output or root / "results_table2"
    out_dir.mkdir(parents=True, exist_ok=True)
    table, lines = [], []
    for name, patients in sets:
        rows = summarise(patients, order)
        lines.append(f"{name} (N = {len(patients)})")
        for r in rows:
            table.append({"patient_set": name, **r})
            k = DECIMALS[r["metric"]]
            lines.append(f"  {LABELS[r['metric']]:<12} {r['mean']:.{k}f} ± {r['sd']:.{k}f} "
                         f"({r['ci95_low']:.{k}f}–{r['ci95_high']:.{k}f})")
        lines.append("")
    lines.append(f"Mean ± sample SD (95 % CI of the mean: bootstrap over patients, B = {N_BOOTSTRAP}, "
                 f"percentile method, seed {SEED}).")

    with open(out_dir / "table2_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_set", "metric", "n", "mean", "sd", "ci95_low", "ci95_high"])
        writer.writeheader()
        writer.writerows(table)
    (out_dir / "table2_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved in {out_dir}")


if __name__ == "__main__":
    main()
