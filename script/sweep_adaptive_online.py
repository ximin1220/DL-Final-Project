import argparse
import itertools
from pathlib import Path


DEFAULT_MODES = [
    "error_only",
    "flow_only",
    "error_or_flow_guarded",
    "error_and_flow",
]


CONFIG_TEMPLATE = """data:

  data_cls: igs.data.infer_data.N3dDataset
  data:
    background_color: [0.0, 0.0, 0.0]

    data_path: {data_path}

    input_height: 512
    input_width: 512

    root_dir: "{root_dir}"

    gs_mode: "start_gs"
    iter: "6000_compress"

    scene_type: "n3d"
    need_rays: True
    max_sh_degree: 3
    start_gs_path: "{start_gs_path}"
    
opt:
  lambda_lpips: 0
  gradient_clip: 1.0
  lambda_depth: 0
  lambda_normal: 0.1

  free_view: {free_view}

  debug: False
  project: "igs"
  exp_name : "test"

  workspace: '{workspace}'

  resume_path: "igs"
  resume_epoch: 15

  resume: 'ckpt/${{opt.resume_path}}/${{opt.resume_epoch}}/pytorch_model.bin'
  resume_cfg: 'ckpt/${{opt.resume_path}}/experiment_config.yaml'

  export_mesh: false
  eval_batch_size: 1
  num_workers: 0

  stream_eval: false
  stream_eval_batch: true

  refine_gs: True
  gs_model_cls: igs.models.gaussian_model.GaussianModel
  use_ntc: False
  use_anchor: False

  use_densify: True
  densify_until_iter: 100
  densify_from_iter: 0
  densification_interval: 20
  densify_grad_threshold: 0.00015
  max_num: 150000

  adaptive_keyframe:
    enable: true
    warmup_frames: {warmup_frames}
    min_gap: {min_gap}
    max_gap: {max_gap}
    error_quantile: {error_quantile}
    flow_quantile: {flow_quantile}
    use_flow_trigger: {use_flow_trigger}
    trigger_mode: {trigger_mode}

  gs_model:
    sh_degree: 3
  training_lr: 
    position_lr_init : 0.0016
    feature_lr : 0.0025
    opacity_lr : 0.05
    scaling_lr : 0.005
    rotation_lr : 0.01

  refine_iterations: 50

  lambda_l1: 0.8
  
  refine_item:
    no_shs: False
    no_opacity: False
    no_scaling: False
    use_mask: False
    use_new_shs: False
"""


def parse_list(raw, cast):
    return [cast(x.strip()) for x in raw.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Generate adaptive-online sweep configs.")
    parser.add_argument(
        "--out-dir",
        default="configs/generated/adaptive_online_sweep",
        help="Directory for generated YAML configs.",
    )
    parser.add_argument(
        "--workspace-prefix",
        default="logs/igs/test",
        help="Workspace prefix used in generated configs.",
    )
    parser.add_argument(
        "--data-path",
        default="sear_steak_total_50_sequential.json",
        help="Sequential split json used by online adaptive inference.",
    )
    parser.add_argument(
        "--root-dir",
        default="/mnt/c/Users/mianx/Desktop/DLP/Final_IGS/demo_deta/release",
        help="Dataset root dir used in generated configs.",
    )
    parser.add_argument(
        "--start-gs-path",
        default="/mnt/c/Users/mianx/Desktop/DLP/Final_IGS/demo_deta/release/sear_steak/colmap_0/start_gs/point_cloud/iteration_6000_compress/point_cloud.ply",
        help="Start GS path used in generated configs.",
    )
    parser.add_argument(
        "--modes",
        default=",".join(DEFAULT_MODES),
        help="Comma-separated trigger modes.",
    )
    parser.add_argument(
        "--min-gaps",
        default="2,3",
        help="Comma-separated min_gap values.",
    )
    parser.add_argument(
        "--max-gaps",
        default="5,7",
        help="Comma-separated max_gap values (recommended <= 7).",
    )
    parser.add_argument(
        "--error-quantiles",
        default="0.8,0.9",
        help="Comma-separated error quantiles.",
    )
    parser.add_argument(
        "--flow-quantiles",
        default="0.8,0.9",
        help="Comma-separated flow quantiles.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=5,
        help="Warmup frames before adaptive triggering starts.",
    )
    parser.add_argument(
        "--free-view",
        choices=["true", "false"],
        default="false",
        help="Whether generated configs should render free views.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = parse_list(args.modes, str)
    min_gaps = parse_list(args.min_gaps, int)
    max_gaps = parse_list(args.max_gaps, int)
    error_quantiles = parse_list(args.error_quantiles, float)
    flow_quantiles = parse_list(args.flow_quantiles, float)

    if any(max_gap > 7 for max_gap in max_gaps):
        print("warning: some max_gap values are > 7; you said you prefer max_gap <= 7.")

    generated = []
    for mode, min_gap, max_gap, err_q, flow_q in itertools.product(
        modes, min_gaps, max_gaps, error_quantiles, flow_quantiles
    ):
        if min_gap >= max_gap:
            continue

        use_flow_trigger = "true" if mode != "error_only" else "false"
        workspace = (
            f"{args.workspace_prefix}/adaptive_"
            f"{mode}_mingap{min_gap}_maxgap{max_gap}_"
            f"eq{str(err_q).replace('.', '')}_fq{str(flow_q).replace('.', '')}"
        )
        file_name = (
            f"adaptive_{mode}_mingap{min_gap}_maxgap{max_gap}_"
            f"eq{str(err_q).replace('.', '')}_fq{str(flow_q).replace('.', '')}.yaml"
        )
        out_path = out_dir / file_name
        content = CONFIG_TEMPLATE.format(
            data_path=args.data_path,
            root_dir=args.root_dir,
            start_gs_path=args.start_gs_path,
            free_view=args.free_view,
            workspace=workspace,
            warmup_frames=args.warmup_frames,
            min_gap=min_gap,
            max_gap=max_gap,
            error_quantile=err_q,
            flow_quantile=flow_q,
            use_flow_trigger=use_flow_trigger,
            trigger_mode=mode,
        )
        out_path.write_text(content, encoding="utf-8")
        generated.append(out_path)

    run_script = out_dir / "run_sweep.sh"
    run_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd \"$(dirname \"$0\")/../../..\"",
        "",
    ]
    for path in generated:
        rel_path = path.as_posix()
        run_lines.append(f"python infer_batch.py --config {rel_path}")
    run_script.write_text("\n".join(run_lines) + "\n", encoding="utf-8")

    print(f"generated {len(generated)} configs in {out_dir}")
    print(f"run script: {run_script}")


if __name__ == "__main__":
    main()
