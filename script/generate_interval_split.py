import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an IGS eval split json with a fixed keyframe interval."
    )
    parser.add_argument(
        "--root-dir",
        required=True,
        help="Dataset root that contains the scene folder, e.g. demo_deta/release",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Scene folder name, e.g. sear_steak",
    )
    parser.add_argument(
        "--interval",
        type=int,
        required=True,
        help="Keyframe interval. Example: 5 means 0->1..5, 5->6..10, ...",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Starting frame index. Default: 0",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Last frame index to include. Default: auto-detect from colmap_* folders",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output json path. Default: <root>/<scene>_total_<N>_interval_<interval>.json",
    )
    return parser.parse_args()


def find_frame_indices(scene_dir: Path):
    frame_indices = []
    for path in scene_dir.iterdir():
        if not path.is_dir():
            continue
        if not path.name.startswith("colmap_"):
            continue
        try:
            frame_indices.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue
    if not frame_indices:
        raise ValueError(f"No colmap_* folders found under: {scene_dir}")
    return sorted(frame_indices)


def build_split(scene_name: str, start_frame: int, end_frame: int, interval: int):
    if interval <= 0:
        raise ValueError("--interval must be > 0")
    if end_frame <= start_frame:
        raise ValueError("--end-frame must be greater than --start-frame")

    items = []
    for cur_frame in range(start_frame, end_frame, interval):
        block_end = min(cur_frame + interval, end_frame)
        for next_frame in range(cur_frame + 1, block_end + 1):
            items.append(
                {
                    "scene_name": scene_name,
                    "cur_frame": f"colmap_{cur_frame}",
                    "next_frame": f"colmap_{next_frame}",
                    "keyframe": 1 if next_frame == cur_frame + 1 else 0,
                }
            )
    return {"train": [], "val": items}


def main():
    args = parse_args()

    root_dir = Path(args.root_dir).expanduser().resolve()
    scene_dir = root_dir / args.scene
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")

    frame_indices = find_frame_indices(scene_dir)
    start_frame = args.start_frame
    end_frame = args.end_frame if args.end_frame is not None else frame_indices[-1]

    if start_frame not in frame_indices:
        raise ValueError(f"start frame colmap_{start_frame} does not exist in {scene_dir}")
    if end_frame not in frame_indices:
        raise ValueError(f"end frame colmap_{end_frame} does not exist in {scene_dir}")

    split = build_split(args.scene, start_frame, end_frame, args.interval)

    total_frames = end_frame - start_frame + 1
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else root_dir / f"{args.scene}_total_{total_frames}_interval_{args.interval}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=4)

    print(f"Wrote split to: {output_path}")
    print(f"Number of val pairs: {len(split['val'])}")
    print(f"Frame range: colmap_{start_frame} -> colmap_{end_frame}")
    print(f"Interval: {args.interval}")


if __name__ == "__main__":
    main()
