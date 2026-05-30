from typing import NamedTuple

import torch
import torch.nn as nn

from diff_gaussian_rasterization import (
    GaussianRasterizationSettings as _BaseSettings,
    GaussianRasterizer as _BaseRasterizer,
)


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    kernel_size: float = 0.0
    require_coord: bool = False
    require_depth: bool = False


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings: GaussianRasterizationSettings):
        super().__init__()
        self.raster_settings = raster_settings
        self._base = _BaseRasterizer(
            _BaseSettings(
                image_height=raster_settings.image_height,
                image_width=raster_settings.image_width,
                tanfovx=raster_settings.tanfovx,
                tanfovy=raster_settings.tanfovy,
                kernel_size=raster_settings.kernel_size,
                bg=raster_settings.bg,
                scale_modifier=raster_settings.scale_modifier,
                viewmatrix=raster_settings.viewmatrix,
                projmatrix=raster_settings.projmatrix,
                sh_degree=raster_settings.sh_degree,
                campos=raster_settings.campos,
                prefiltered=raster_settings.prefiltered,
                require_depth=raster_settings.require_depth,
                debug=raster_settings.debug,
            )
        )

    def markVisible(self, positions):
        return self._base.markVisible(positions)

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        shs=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
    ):
        color, radii, depth, mdepth, alpha, normal = self._base(
            means3D=means3D,
            means2D=means2D,
            opacities=opacities,
            shs=shs,
            colors_precomp=colors_precomp,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        coord_shape = (2, self.raster_settings.image_height, self.raster_settings.image_width)
        expected_coord = torch.zeros(coord_shape, device=color.device, dtype=color.dtype)
        median_coord = torch.zeros_like(expected_coord)
        return color, radii, expected_coord, median_coord, depth, mdepth, alpha, normal

