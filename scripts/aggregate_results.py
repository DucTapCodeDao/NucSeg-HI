"""Build results tables (mean ± std over seeds) from outputs/*/seed*/summary.json.
STATUS: implemented (repo setup). Usage:
    python scripts/aggregate_results.py [--output-root outputs]
Writes results/tables/all_runs.csv, summary_<group>.csv and summary_<group>.md
(group = step1_loss, step2_arch, step3_extension). Copy the .md tables into the report.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

from nucseg.engine.aggregate import collect_summaries, mean_std_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--out-dir", default="results/tables")
    args = ap.parse_args()
    df = collect_summaries(args.output_root)
    if df.empty:
        print(f"No summary.json found under {args.output_root}/*/seed*/")
        return
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_runs.csv", index=False)
    groups = df["group"].unique() if "group" in df else ["all"]
    for g in groups:
        sub = df[df["group"] == g] if "group" in df else df
        table = mean_std_table(sub)
        table.to_csv(out / f"summary_{g}.csv", index=False)
        try:
            md = table.to_markdown(index=False)  # needs `tabulate`
        except ImportError:
            md = table.to_string(index=False)
        (out / f"summary_{g}.md").write_text(md, encoding="utf-8")
        print(f"\n## {g}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
