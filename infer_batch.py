import time
from dataclasses import dataclass, field
import os
import random
import numpy as np
import torch

from accelerate import Accelerator, DistributedDataParallelKwargs
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from igs.IGS import IGS
import kiui
import torch.nn.functional as F
from igs.utils.typing import *
from igs.utils.config import parse_structured
import shutil, pathlib
from omegaconf import OmegaConf
from igs.utils.system_utils import mkdir_p,save_tensor_2_npy
from torch.utils.tensorboard import SummaryWriter
from einops import rearrange
import cv2
import math
from diff_gaussian_rasterization_rade import GaussianRasterizationSettings as GaussianRasterizationSettings_rade, GaussianRasterizer as GaussianRasterizer_rade

from igs.utils.loss_utils import l1_loss, ssim
import torch.nn as nn
import igs
from icecream import ic
from tqdm import tqdm
import json
import torchvision


from random import randint
from igs.models.gs import Camera
from igs.models.gs import load_from_radegs
from igs.utils.ops import scale_tensor_batch, scale_tensor, select_points_bbox, position_embedding
import time
def forward_single_view(
    gs,
    viewpoint_camera: Camera,
    background_color: Optional[Float[Tensor, "3"]],
    sh_degree = 3,
    # need_depth = False,
    ):
        ret = {}
        
        bg_color = background_color

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        screenspace_points = torch.zeros_like(gs.get_xyz, dtype=gs.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass
        

        raster_settings = GaussianRasterizationSettings_rade(
            image_height=int(viewpoint_camera.height),
            image_width=int(viewpoint_camera.width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=1.0,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform.float(),
            sh_degree=sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=False,

            #rade-GS的默认参数
            kernel_size = 0.0,
            require_coord = True,
            require_depth = True,

        )
        rasterizer = GaussianRasterizer_rade(raster_settings=raster_settings)

        means3D = gs.get_xyz

        means2D = screenspace_points.contiguous().float()
        opacity = gs.get_opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.
        scales = None
        rotations = None
        cov3D_precomp = None
        scales = gs.get_scaling 

        rotations = gs.get_rotation

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        colors_precomp = None

        shs = gs.get_features


        rendered_image, radii,rendered_expected_coord, rendered_median_coord, rendered_expected_depth, rendered_median_depth, rendered_alpha, rendered_normal = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)


        ret = {
            "images_pred": rendered_image,#.permute(1, 2, 0),
            "bg_color": bg_color,
            "depth_pred": rendered_expected_depth,
            "radii": radii,
            "visibility_filter" : radii > 0,
            "viewspace_points": screenspace_points,

        }
        return ret
def test_rendering_speed(batch):
    view_num = batch['c2w_output'].shape[1]
    cam_list = []
    gs_model = batch["gs"][0]
    for i in range(view_num):
        c2w = batch['c2w_output'][0,i]#不能用test view

        FOV = batch['FOV'][0]
        bg = batch['background_color'][0]
        cam = Camera.from_c2w(c2w, FOV,  batch['resolution'][0])
        cam_list.append(cam)

    duration = []

    for i in range(3):
        for cam in tqdm(cam_list):
            start = time.time()
            render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=3)
            duration.append(time.time()-start)
    fps = 1/np.mean(duration)
    return  fps


def compute_motion_score(gs):
    xyz_score = 0.0
    rot_score = 0.0

    if getattr(gs, "resi_xyz", None) is not None and gs.resi_xyz.numel() > 0:
        xyz_score = torch.linalg.vector_norm(gs.resi_xyz.detach(), ord=2, dim=-1).mean().item()

    if getattr(gs, "resi_rotation", None) is not None and gs.resi_rotation.numel() > 0:
        quat = F.normalize(gs.resi_rotation.detach(), dim=-1)
        quat_w = torch.clamp(torch.abs(quat[:, 0]), 0.0, 1.0)
        rot_score = (2.0 * torch.arccos(quat_w)).mean().item()

    return {
        "translation": xyz_score,
        "rotation": rot_score,
        "combined": xyz_score + rot_score,
    }


def compute_error_score(pred_image, gt_image):
    pred_image = torch.clamp(pred_image.detach(), 0, 1)
    gt_image = gt_image.detach()
    l1 = torch.mean(torch.abs(pred_image - gt_image)).item()
    mse = torch.mean((pred_image - gt_image) ** 2).item()
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    return {
        "l1": l1,
        "mse": mse,
        "psnr": psnr,
    }


def compute_optical_flow_score(cur_image, next_image):
    def _to_gray_uint8(image):
        image = torch.clamp(image.detach(), 0, 1).float().cpu()
        image = image.permute(1, 2, 0).numpy()
        image = (image * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    cur_gray = _to_gray_uint8(cur_image)
    next_gray = _to_gray_uint8(next_image)

    flow = cv2.calcOpticalFlowFarneback(
        cur_gray,
        next_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    magnitude = np.linalg.norm(flow, axis=2)
    return {
        "mean": float(np.mean(magnitude)),
        "p90": float(np.percentile(magnitude, 90)),
        "max": float(np.max(magnitude)),
    }


def compute_history_quantile(history, quantile, fallback=None):
    if len(history) == 0:
        return fallback
    return float(np.quantile(np.asarray(history, dtype=np.float32), quantile))


def infer(cfg):
    cfg.data.data.up_sample = cfg.system.up_sample
    num_workers = int(cfg.opt.get("num_workers", 0))
    adaptive_cfg = cfg.opt.get("adaptive_keyframe", {})
    adaptive_enabled = bool(adaptive_cfg.get("enable", False))
    adaptive_min_gap = int(adaptive_cfg.get("min_gap", 3))
    adaptive_max_gap = int(adaptive_cfg.get("max_gap", 10))
    adaptive_warmup = int(adaptive_cfg.get("warmup_frames", 5))
    adaptive_error_quantile = float(adaptive_cfg.get("error_quantile", 0.9))
    adaptive_flow_quantile = float(adaptive_cfg.get("flow_quantile", 0.9))
    adaptive_use_flow = bool(adaptive_cfg.get("use_flow_trigger", True))
    adaptive_trigger_mode = str(adaptive_cfg.get("trigger_mode", "error_or_flow_guarded"))

    dataset = igs.find(cfg.data.data_cls)(cfg.data.data,training=False)
    dataloader_batch_size = 1 if getattr(dataset, "group_by_cur_frame", False) else cfg.opt.eval_batch_size
    dataloader = DataLoader(dataset,
                        batch_size=dataloader_batch_size, 
                        num_workers=num_workers,
                        shuffle=False,#False
                        collate_fn=dataset.collate
                    )
    
    if cfg.opt.free_view:
        dataset.get_spiral()
        free_views = []
    
    if cfg.opt.refine_gs:
        # build key frame
        dataset.build_refine_dataset(cfg.opt.eval_batch_size)



    model = IGS(cfg.system).to(device)
    if cfg.opt.stream_eval:
        model.set_stream_eval()
    elif cfg.opt.stream_eval_batch:
        model.stream_eval_batch = True
    ckpt = torch.load(cfg.opt.resume, map_location='cpu')
    


    state_dict = model.state_dict()
    for k, v in ckpt.items():
        if k in state_dict: 
            if state_dict[k].shape == v.shape:
                state_dict[k].copy_(v)
    print("load model ckpt done")

    print("batched inference step", len(dataloader))
    print("current workspace", cfg.opt.workspace)
    psnrs = []
    mask_num = []#number of masked
    points_num = [] #number of keyframe points
    out_images = []
    frame_scores = []
    pbar = tqdm(enumerate(dataloader), total = len(dataloader))
    big_mask = None
    perframe_times = []
    error_history = []
    flow_history = []
    last_keyframe_frame = 0

    if model.render.cfg.sh_degree != cfg.data.data.max_sh_degree:
        # align training sh_degree to eval sh_degree
        print(f"reset sh_degree to {cfg.data.data.max_sh_degree}")
        model.render.cfg.sh_degree = cfg.data.data.max_sh_degree

    for idx, batch in pbar:
        batch = todevice(batch)

        # prepare input to AGM net
        if idx==0:
            start_gs = batch["gs"][0]
            print("start point num:",start_gs.get_xyz.shape[0])
            start_depth = batch["depth"]
            start_history = None
            fps = test_rendering_speed(batch)

        else:            
            start_depth = depth_pred.repeat(batch["cur_images_input"].shape[0],1,1,1)
            start_gs = stream_gs
            batch["depth"] = start_depth # from last
            batch["gs"] = [start_gs]

        start_time = time.time()

        #AGM net inference
        out = model(batch)

        duration = time.time()-start_time# the duration of AGM-Net inference

        perframe_times += [duration / batch['images_output'].shape[0] for i in range(batch['images_output'].shape[0])]

        pred_images = out['images_pred'][:,0:1]
        out_images.extend([img for img in pred_images.detach().squeeze(1).cpu()])

        # compute PSNR
        gt_images = batch['images_output'][:,0:1]
        pred_images = torch.clamp(pred_images,0,1)
        psnr = -10 * torch.log10(torch.mean((pred_images.detach() - gt_images) ** 2, dim=(1,2,3,4)))
        psnrs += psnr.tolist()

        item_indices = batch.get("item_indices")
        if item_indices is None:
            batch_item_start = idx * cfg.opt.eval_batch_size
            item_indices = torch.arange(
                batch_item_start,
                batch_item_start + len(out["3dgs"]),
                device=pred_images.device,
                dtype=torch.long,
            )
        for frame_offset, gs_frame in enumerate(out["3dgs"]):
            item_idx = int(item_indices[frame_offset].item())
            item_meta = dataset.items[item_idx] if item_idx < len(dataset.items) else {}
            motion_score = compute_motion_score(gs_frame)
            error_score = compute_error_score(pred_images[frame_offset], gt_images[frame_offset])
            flow_score = compute_optical_flow_score(
                batch["cur_images_input"][frame_offset, 0],
                batch["next_images_input"][frame_offset, 0],
            )
            frame_record = {
                "frame_index": item_idx + 1,
                "scene_name": item_meta.get("scene_name", ""),
                "cur_frame": item_meta.get("cur_frame", ""),
                "next_frame": item_meta.get("next_frame", ""),
                "source_is_keyframe": item_meta.get("keyframe", 0),
                "motion_score": motion_score["combined"],
                "motion_translation": motion_score["translation"],
                "motion_rotation": motion_score["rotation"],
                "error_score": error_score["l1"],
                "mse": error_score["mse"],
                "psnr_before_refine": error_score["psnr"],
                "flow_score": flow_score["mean"],
                "flow_p90": flow_score["p90"],
                "flow_max": flow_score["max"],
            }
            frame_scores.append(frame_record)
            print(
                f"[frame {frame_record['frame_index']:03d}] "
                f"{frame_record['cur_frame']} -> {frame_record['next_frame']} "
                f"motion={frame_record['motion_score']:.6f} "
                f"(xyz={frame_record['motion_translation']:.6f}, rot={frame_record['motion_rotation']:.6f}) "
                f"flow={frame_record['flow_score']:.6f} "
                f"(p90={frame_record['flow_p90']:.6f}) "
                f"error_l1={frame_record['error_score']:.6f} "
                f"psnr={frame_record['psnr_before_refine']:.4f}"
            )

        depth_pred = out['depth_pred'][-1:,1:].squeeze(2)
        stream_gs = out["3dgs"][-1]
        mask_num.append(len(stream_gs.mask))
        points_num.append(stream_gs.get_xyz.shape[0])

        adaptive_refine_index = None
        if adaptive_enabled:
            current_record = frame_scores[-1]
            current_frame_index = current_record["frame_index"]
            current_gap = current_frame_index - last_keyframe_frame
            error_threshold = compute_history_quantile(
                error_history, adaptive_error_quantile, fallback=current_record["error_score"]
            )
            flow_threshold = compute_history_quantile(
                flow_history, adaptive_flow_quantile, fallback=current_record["flow_score"]
            )
            error_median = compute_history_quantile(
                error_history, 0.5, fallback=current_record["error_score"]
            )
            error_hit = current_record["error_score"] > error_threshold
            flow_hit = current_record["flow_score"] > flow_threshold
            flow_guarded_hit = flow_hit and current_record["error_score"] > error_median

            adaptive_reason = ""
            if current_gap >= adaptive_max_gap:
                adaptive_reason = "max_gap"
            elif current_gap >= adaptive_min_gap and len(error_history) >= adaptive_warmup:
                if adaptive_trigger_mode == "error_only":
                    if error_hit:
                        adaptive_reason = "error"
                elif adaptive_trigger_mode == "flow_only":
                    if adaptive_use_flow and flow_hit:
                        adaptive_reason = "flow"
                elif adaptive_trigger_mode == "error_and_flow":
                    if adaptive_use_flow and error_hit and flow_hit:
                        adaptive_reason = "error_and_flow"
                elif adaptive_trigger_mode == "error_or_flow":
                    if error_hit:
                        adaptive_reason = "error"
                    elif adaptive_use_flow and flow_hit:
                        adaptive_reason = "flow"
                else:
                    if error_hit:
                        adaptive_reason = "error"
                    elif adaptive_use_flow and flow_guarded_hit:
                        adaptive_reason = "flow"

            current_record["gap_from_keyframe"] = current_gap
            current_record["error_threshold"] = error_threshold
            current_record["flow_threshold"] = flow_threshold
            current_record["error_hit"] = error_hit
            current_record["flow_hit"] = flow_hit
            current_record["trigger_mode"] = adaptive_trigger_mode
            current_record["adaptive_reason"] = adaptive_reason
            current_record["adaptive_trigger"] = bool(adaptive_reason)

            if adaptive_reason:
                adaptive_refine_index = current_frame_index
                print(
                    f"[adaptive] trigger frame={current_frame_index:03d} "
                    f"reason={adaptive_reason} gap={current_gap} "
                    f"error={current_record['error_score']:.6f}/{error_threshold:.6f} "
                    f"flow={current_record['flow_score']:.6f}/{flow_threshold:.6f}"
                )

            error_history.append(current_record["error_score"])
            flow_history.append(current_record["flow_score"])


        if cfg.opt.refine_gs:
            # key-frame guided streaming
            start_time = time.time()
            default_refine_index = int(batch.get("block_end_index", torch.tensor((idx + 1) * cfg.opt.eval_batch_size)).item())
            refine_index = None
            if adaptive_enabled:
                refine_index = adaptive_refine_index
            elif default_refine_index in getattr(dataset, "refine_items_set", set()):
                refine_index = default_refine_index

            refine_entry = dataset.get_refine_entry(refine_index) if refine_index is not None else None
            if refine_index is not None and refine_entry is not None:
                with torch.enable_grad():

                    viewpoint_cam = None

                    gs_model = igs.find(cfg.opt.gs_model_cls)(cfg.opt.gs_model)
                    if cfg.opt.use_anchor:
                        gs_model.anchor_idx = model.pre_compute_states["fps_idx_precompute"]
                    opt_all = True

                    #convert stream gs model to a GaussianModel 
                    gs_model.load_fromstream(stream_gs, cfg.opt.training_lr, refine_item=cfg.opt.refine_item, mask=big_mask)
                    if cfg.opt.use_densify:
                        gs_model.max_num = cfg.opt.max_num
                        model.reset_pre_compute_states()

                    # iterations = cfg.opt.refine_iterations
                    # if (idx+1) % 50 ==0:
                    #     iterations = 150

                    for iteration in range(cfg.opt.refine_iterations):
                        if not viewpoint_cam:
                            viewpoint_cam = refine_entry["c2ws"].copy()
                            viewpoint_img = refine_entry["images"].copy()

                        pick = randint(0, len(viewpoint_cam)-1)
                        c2w = viewpoint_cam.pop(pick).to("cuda")
                        gt_image = viewpoint_img.pop(pick).to("cuda")
                        FOV = refine_entry["FOV"].to("cuda")
                        bg = refine_entry["bg"].to("cuda")
                        cam = Camera.from_c2w(c2w, FOV,  gt_image.shape[-2:])
                        if cfg.opt.use_ntc:
                            gs_model.query_ntc()
                        elif cfg.opt.use_anchor:
                            gs_model.query_ir_grid()
                        render_pkg = forward_single_view(gs_model, cam, bg, sh_degree=cfg.data.data.max_sh_degree)
                        render_image, radii, visibility_filter, viewspace_point_tensor = render_pkg["images_pred"], render_pkg["radii"], render_pkg["visibility_filter"], render_pkg["viewspace_points"]
                        psnr = -10 * torch.log10(torch.mean((render_image.detach() - gt_image) ** 2))
                        Ll1_render = l1_loss(render_image, gt_image)

                        rgb_loss = cfg.opt.lambda_l1 * Ll1_render +(1-cfg.opt.lambda_l1) * (1.0 - ssim(render_image, gt_image.unsqueeze(0), size_average=False))
                        loss = rgb_loss
                        loss.backward()
                        with torch.no_grad():
                            if cfg.opt.use_densify:
                                
                                if iteration < cfg.opt.densify_until_iter:
                                    # Keep track of max radii in image-space for pruning
                                    gs_model.max_radii2D[visibility_filter] = torch.max(gs_model.max_radii2D[visibility_filter], radii[visibility_filter])
                                    gs_model.add_densification_stats(viewspace_point_tensor, visibility_filter)

                                    if iteration > cfg.opt.densify_from_iter and iteration % cfg.opt.densification_interval == 0:
                                        size_threshold =  None
                                        control_max = True
                                        if "control_max" in cfg.opt:
                                            control_max = cfg.opt.control_max
                                        #max points bounded densify
                                        gs_model.densify_and_prune(cfg.opt.densify_grad_threshold, 0.005, batch["radius"][0], size_threshold,control_max=control_max)
                
                            gs_model.optimizer.step()
                            gs_model.optimizer.zero_grad(set_to_none = True)

                    stream_gs = gs_model.convert2stream()
                    if adaptive_enabled:
                        last_keyframe_frame = refine_index

                c2w = batch["c2w_output"][0,0]                
                FOV = batch["FOV"][0]

                cam = Camera.from_c2w(c2w, FOV, batch['resolution'][0])
                render_pkg = forward_single_view(gs_model, cam, batch['background_color'][0], sh_degree=cfg.data.data.max_sh_degree)
                render_image, depth_pred_ = render_pkg["images_pred"], render_pkg["depth_pred"]

                render_image = torch.clamp(render_image,0,1)

                gt_images = gt_images[-1].detach()
                psnr = -10 * torch.log10(torch.mean((render_image - gt_images) ** 2))
                psnrs[-1] = psnr.item()

                out_images[-1] = render_image.detach().cpu()
                out["3dgs"][-1] = stream_gs

        if cfg.opt.free_view:
            #generate free view
            start_view = int(batch.get("block_start_index", torch.tensor(idx * cfg.opt.eval_batch_size)).item())
            free_view_gs_model = igs.find(cfg.opt.gs_model_cls)(cfg.opt.gs_model)
            for i in range(len(out["3dgs"])):
                gs = out["3dgs"][i]
                c2w = dataset.free_poses[start_view+i].to("cuda")
                # c2w = batch["c2w_output"][0,0]                

                # print(c2w)
                FOV = batch["FOV"][0]

                cam = Camera.from_c2w(c2w, FOV, batch['resolution'][0])
                free_view_gs_model.load_fromstream(gs, cfg.opt.training_lr, refine_item=cfg.opt.refine_item, mask=big_mask)

                render_pkg = forward_single_view(free_view_gs_model, cam, batch['background_color'][0], sh_degree=cfg.data.data.max_sh_degree)
                render_image, depth_pred_ = render_pkg["images_pred"], render_pkg["depth_pred"]
                free_views.append(render_image)


        perframe_times[-1]+=time.time()-start_time # add key-frame refine time to per-frame time
        historry_state = out.get("motion_feature", None)




    print("avg psnrs:", np.mean(psnrs))
    total_time = pbar.format_dict['elapsed'] # use all the time, same with the paper report
    print("total time", total_time)
    print("per frame train time:", total_time/len(psnrs))
    result = {
        'psnr': {f"frame_{i+1}": psnrs[i] for i in range(len(psnrs))},
        "avg": np.mean(psnrs),
        "total_time": total_time,
        "mask_num": mask_num,
        "points_num": points_num,
        "fps": fps,
        "per_frame_times": perframe_times,
        "frame_scores": frame_scores,
    }
    resultes_path = f'{cfg.opt.workspace}/results.json'
    with open(resultes_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False,indent=4)
    os.makedirs(f'{cfg.opt.workspace}/eval_pred/', exist_ok=True)
    for idx, img in enumerate(out_images):
        torchvision.utils.save_image(img, f'{cfg.opt.workspace}/eval_pred/train_pred_images_{idx+1}.png')
    
    if cfg.opt.free_view:
        os.makedirs(f'{cfg.opt.workspace}/free_views/', exist_ok=True)
        for idx, img in enumerate(free_views):
            torchvision.utils.save_image(img, f'{cfg.opt.workspace}/free_views/train_pred_images_{idx+1}.png')


def transpose_2_write(img_tensor):
    #b v c h w
    assert len(img_tensor.shape) == 5
    c = img_tensor.shape[2]
    img_np = img_tensor.detach().cpu().numpy() # [B, V, 3, output_size, output_size]
    img_np = img_np.transpose(0, 3, 1, 4, 2).reshape(-1, img_np.shape[1] * img_np.shape[3], 3) # [B*output_size, V*output_size, 3]
    return img_np

if __name__ == "__main__":
    import argparse
    import subprocess
    from igs.utils.config import ExperimentConfig, load_config
    # from tgs.data import CustomImageOrbitDataset
    from igs.utils.misc import todevice, get_device

    parser = argparse.ArgumentParser("Triplane Gaussian Splatting")
    parser.add_argument("--config", required=True, help="path to config file")
    parser.add_argument("--out", default="outputs", help="path to output folder")
    parser.add_argument("--cam_dist", default=1.9, type=float, help="distance between camera center and scene center")
    parser.add_argument("--image_preprocess", action="store_true", help="whether to segment the input image by rembg and SAM")
    args, extras = parser.parse_known_args()

    device = get_device()

    cfg: ExperimentConfig = load_config(args.config, cli_args=extras)
    
    resume_cfg: ExperimentConfig = load_config(cfg.opt.resume_cfg)
    cfg.system = resume_cfg.system
    
    os.makedirs(cfg.opt.workspace,exist_ok=True)
    # convert ExperimentConfig to DictConfig

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    # save as yaml
    with open(os.path.join(cfg.opt.workspace,'experiment_config.yaml'), 'w') as f:
        OmegaConf.save(config=cfg_dict, f=f)

    ic.disable()

    with torch.no_grad():
        infer(cfg)






