import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean


def safe_mean(values):
    return mean(values) if values else None


def parse_run_name(run_name: str):
    row = {
        "mode": "",
        "min_gap": "",
        "max_gap": "",
        "error_quantile": "",
        "flow_quantile": "",
        "setting": run_name,
    }

    adaptive_match = re.match(
        r"adaptive_(?P<mode>.+)_mingap(?P<min_gap>\d+)_maxgap(?P<max_gap>\d+)_eq(?P<eq>\d+)_fq(?P<fq>\d+)$",
        run_name,
    )
    if adaptive_match:
        mode = adaptive_match.group("mode")
        min_gap = int(adaptive_match.group("min_gap"))
        max_gap = int(adaptive_match.group("max_gap"))
        eq = adaptive_match.group("eq")
        fq = adaptive_match.group("fq")
        error_quantile = float(f"{eq[0]}.{eq[1:]}") if len(eq) > 1 else float(eq)
        flow_quantile = float(f"{fq[0]}.{fq[1:]}") if len(fq) > 1 else float(fq)

        row.update(
            {
                "mode": mode,
                "min_gap": min_gap,
                "max_gap": max_gap,
                "error_quantile": error_quantile,
                "flow_quantile": flow_quantile,
                "setting": (
                    f"mode={mode}, min_gap={min_gap}, max_gap={max_gap}, "
                    f"error_q={error_quantile}, flow_q={flow_quantile}"
                ),
            }
        )
        return row

    baseline_match = re.match(r"baseline_interval(?P<interval>\d+)$", run_name)
    if baseline_match:
        interval = int(baseline_match.group("interval"))
        row["setting"] = f"baseline interval={interval}"
        row["max_gap"] = interval
        return row

    return row


def summarize_result(result_path: Path):
    with result_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    frame_scores = data.get("frame_scores", [])
    adaptive_triggers = [x for x in frame_scores if x.get("adaptive_trigger")]
    error_triggers = [x for x in adaptive_triggers if x.get("adaptive_reason") == "error"]
    flow_triggers = [x for x in adaptive_triggers if x.get("adaptive_reason") == "flow"]
    max_gap_triggers = [x for x in adaptive_triggers if x.get("adaptive_reason") == "max_gap"]
    both_triggers = [x for x in adaptive_triggers if x.get("adaptive_reason") == "error_and_flow"]
    run_name = result_path.parent.name
    parsed = parse_run_name(run_name)

    row = {
        "run_name": run_name,
        "setting": parsed["setting"],
        "mode": parsed["mode"],
        "min_gap": parsed["min_gap"],
        "max_gap": parsed["max_gap"],
        "error_quantile": parsed["error_quantile"],
        "flow_quantile": parsed["flow_quantile"],
        "results_path": str(result_path),
        "avg_psnr": data.get("avg"),
        "total_time": data.get("total_time"),
        "fps": data.get("fps"),
        "mean_per_frame_time": safe_mean(data.get("per_frame_times", [])),
        "last_points_num": data.get("points_num", [None])[-1] if data.get("points_num") else None,
        "max_points_num": max(data.get("points_num", [])) if data.get("points_num") else None,
        "mean_motion_score": safe_mean([x.get("motion_score") for x in frame_scores]),
        "mean_flow_score": safe_mean([x.get("flow_score") for x in frame_scores]),
        "mean_error_score": safe_mean([x.get("error_score") for x in frame_scores]),
        "trigger_count": len(adaptive_triggers),
        "error_trigger_count": len(error_triggers),
        "flow_trigger_count": len(flow_triggers),
        "max_gap_trigger_count": len(max_gap_triggers),
        "error_and_flow_trigger_count": len(both_triggers),
        "trigger_frames": ",".join(str(x.get("frame_index")) for x in adaptive_triggers),
    }
    return row


def main():
    parser = argparse.ArgumentParser(description="Summarize IGS experiment results.json files.")
    parser.add_argument(
        "--results-root",
        default="logs/igs/test",
        help="Root directory to recursively search for results.json",
    )
    parser.add_argument(
        "--output",
        default="logs/igs/test/results_summary.csv",
        help="CSV output path",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result_files = sorted(results_root.rglob("results.json"))
    rows = [summarize_result(path) for path in result_files]

    if not rows:
        print(f"no results.json found under {results_root}")
        return

    preferred_order = [
        "run_name",
        "setting",
        "mode",
        "min_gap",
        "max_gap",
        "error_quantile",
        "flow_quantile",
        "avg_psnr",
        "total_time",
        "fps",
        "mean_per_frame_time",
        "last_points_num",
        "max_points_num",
        "mean_motion_score",
        "mean_flow_score",
        "mean_error_score",
        "trigger_count",
        "error_trigger_count",
        "flow_trigger_count",
        "max_gap_trigger_count",
        "error_and_flow_trigger_count",
        "trigger_frames",
        "results_path",
    ]
    fieldnames = [name for name in preferred_order if name in rows[0]]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
