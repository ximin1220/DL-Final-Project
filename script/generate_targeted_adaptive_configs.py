from pathlib import Path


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

  free_view: false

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


EXPERIMENTS = [
    {
        "name": "r2_error_only_mingap2_maxgap7_eq080",
        "trigger_mode": "error_only",
        "min_gap": 2,
        "max_gap": 7,
        "error_quantile": 0.80,
        "flow_quantile": 0.90,
        "use_flow_trigger": "false",
    },
    {
        "name": "r2_error_only_mingap2_maxgap7_eq085",
        "trigger_mode": "error_only",
        "min_gap": 2,
        "max_gap": 7,
        "error_quantile": 0.85,
        "flow_quantile": 0.90,
        "use_flow_trigger": "false",
    },
    {
        "name": "r2_error_only_mingap2_maxgap7_eq090",
        "trigger_mode": "error_only",
        "min_gap": 2,
        "max_gap": 7,
        "error_quantile": 0.90,
        "flow_quantile": 0.90,
        "use_flow_trigger": "false",
    },
    {
        "name": "r2_error_only_mingap3_maxgap7_eq085",
        "trigger_mode": "error_only",
        "min_gap": 3,
        "max_gap": 7,
        "error_quantile": 0.85,
        "flow_quantile": 0.90,
        "use_flow_trigger": "false",
    },
    {
        "name": "r2_guarded_mingap3_maxgap5_eq090_fq090",
        "trigger_mode": "error_or_flow_guarded",
        "min_gap": 3,
        "max_gap": 5,
        "error_quantile": 0.90,
        "flow_quantile": 0.90,
        "use_flow_trigger": "true",
    },
    {
        "name": "r2_guarded_mingap3_maxgap5_eq092_fq090",
        "trigger_mode": "error_or_flow_guarded",
        "min_gap": 3,
        "max_gap": 5,
        "error_quantile": 0.92,
        "flow_quantile": 0.90,
        "use_flow_trigger": "true",
    },
    {
        "name": "r2_guarded_mingap3_maxgap5_eq090_fq095",
        "trigger_mode": "error_or_flow_guarded",
        "min_gap": 3,
        "max_gap": 5,
        "error_quantile": 0.90,
        "flow_quantile": 0.95,
        "use_flow_trigger": "true",
    },
    {
        "name": "r2_guarded_mingap3_maxgap5_eq092_fq095",
        "trigger_mode": "error_or_flow_guarded",
        "min_gap": 3,
        "max_gap": 5,
        "error_quantile": 0.92,
        "flow_quantile": 0.95,
        "use_flow_trigger": "true",
    },
    {
        "name": "r2_efficiency_mingap2_maxgap7_eq075_fq075",
        "trigger_mode": "error_and_flow",
        "min_gap": 2,
        "max_gap": 7,
        "error_quantile": 0.75,
        "flow_quantile": 0.75,
        "use_flow_trigger": "true",
    },
    {
        "name": "r2_efficiency_mingap2_maxgap7_eq080_fq075",
        "trigger_mode": "error_and_flow",
        "min_gap": 2,
        "max_gap": 7,
        "error_quantile": 0.80,
        "flow_quantile": 0.75,
        "use_flow_trigger": "true",
    },
]


def main():
    out_dir = Path("configs/generated/adaptive_targeted_round2")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = "sear_steak_total_50_sequential.json"
    root_dir = "/mnt/c/Users/mianx/Desktop/DLP/Final_IGS/demo_deta/release"
    start_gs_path = (
        "/mnt/c/Users/mianx/Desktop/DLP/Final_IGS/demo_deta/release/"
        "sear_steak/colmap_0/start_gs/point_cloud/iteration_6000_compress/point_cloud.ply"
    )
    warmup_frames = 5
    workspace_prefix = "logs/igs/test"

    generated = []
    for exp in EXPERIMENTS:
        workspace = f"{workspace_prefix}/{exp['name']}"
        content = CONFIG_TEMPLATE.format(
            data_path=data_path,
            root_dir=root_dir,
            start_gs_path=start_gs_path,
            workspace=workspace,
            warmup_frames=warmup_frames,
            min_gap=exp["min_gap"],
            max_gap=exp["max_gap"],
            error_quantile=exp["error_quantile"],
            flow_quantile=exp["flow_quantile"],
            use_flow_trigger=exp["use_flow_trigger"],
            trigger_mode=exp["trigger_mode"],
        )
        out_path = out_dir / f"{exp['name']}.yaml"
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        generated.append(out_path)

    run_script = out_dir / "run_sweep.sh"
    run_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd \"$(dirname \"$0\")/../../..\"",
        "",
    ]
    for path in generated:
        run_lines.append(f"python infer_batch.py --config {path.as_posix()}")
    with run_script.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(run_lines) + "\n")

    print(f"generated {len(generated)} configs in {out_dir}")
    print(f"run script: {run_script}")


if __name__ == "__main__":
    main()
