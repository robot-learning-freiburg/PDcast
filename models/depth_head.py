from typing import Tuple, Union, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from torch import Tensor, nn
from mmengine.model import ModuleList
from mmcv.cnn.bricks.transformer import PatchEmbed
from mmcls.models.backbones.swin_transformer import SwinBlockSequence
import torch.distributed as dist

class SpatioTemporalForecasterHead(nn.Module):

    def __init__(self, encoder_name: str, num_ch_enc: ArrayLike, forecast_frames: List[int],
                 context_frames: List[int], num_heads: List[int]=[3,6,12,24],
                 proj_channel: List[int]=[96, 96, 96, 96], embed_dims: List[int]=[96, 96, 96, 96],
                 depths: List[int]=[2, 2, 2, 2], dilations: List[tuple]=[(1,6), (1,1), (6,21), (18,15), (6,3)]):
        super().__init__()

        assert len(num_heads) == len(num_ch_enc), "Number of heads must match number of layers"
        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = np.array([32, 64, 128, 256])
        self.scales = range(len(self.num_ch_enc))
        self.encoder_name = encoder_name
        self.embed_dims = embed_dims
        self.depths = depths
        self.num_heads = num_heads
        self.proj_channel = proj_channel
        self.past_frames = context_frames
        self.forecast_frames = forecast_frames

        self.outputs = {}

        self.projection_layers_global = ModuleList()
        self.projection_layers_b = ModuleList()
        self.swin_blocks = ModuleList()
        self.swin_blocks_b = ModuleList()
        self.deproject_layers = ModuleList()
        self.deproject_layers_b = ModuleList()
        self.patch_embeds = ModuleList()
        self.patch_embeds_b = ModuleList()
        self.dpcs = ModuleList()

        if dist.is_initialized():
            BatchNorm = nn.SyncBatchNorm
        else:
            BatchNorm = nn.BatchNorm2d

        for s in self.scales:
            patch_cfg = dict(
                in_channels=proj_channel[s],
                embed_dims=self.embed_dims[s],
                conv_type='Conv2d',
                kernel_size=1,
                stride=1,
                norm_cfg=dict(type='LN'),
            )

            patch_cfg_concat = dict(
                in_channels=proj_channel[s] * 2,
                embed_dims=self.embed_dims[s] * 2,
                conv_type='Conv2d',
                kernel_size=1,
                stride=1,
                norm_cfg=dict(type='LN'),
            )

            self.dpcs.append(DPC(proj_channel[s] * 3, proj_channel[s], dilations))
            self.patch_embeds.append(PatchEmbed(**patch_cfg_concat))
            self.patch_embeds_b.append(PatchEmbed(**patch_cfg))
            self.projection_layers_b.append(nn.Conv2d(in_channels=self.num_ch_enc[s], out_channels=proj_channel[s], kernel_size=1))

            if encoder_name == "swin":
                self.swin_blocks.append(SwinBlockSequence(self.embed_dims[s] * 2, self.depths[s], self.num_heads[s]))
                self.swin_blocks_b.append(SwinBlockSequence(self.embed_dims[s], self.depths[s], self.num_heads[s]))

            self.deproject_layers.append(nn.Conv2d(in_channels=proj_channel[s] * 2 + self.num_ch_enc[s], out_channels=self.num_ch_enc[s], kernel_size=1))
            self.deproject_layers_b.append(nn.Conv2d(in_channels=proj_channel[s] + self.num_ch_enc[s], out_channels=self.num_ch_enc[s], kernel_size=1))

        for s in self.scales:
            projection_layers = ModuleList()
            for i in range(len(self.past_frames)):
                projection_layers.append(nn.Conv2d(in_channels=self.num_ch_enc[s], out_channels=proj_channel[s], kernel_size=1))
            self.projection_layers_global.append(projection_layers)


    def forward(self, in_feats: Tensor):
        spatio_temporal_feats = []

        for s in self.scales:
            scale_proj_feats = []
            for i in range(len(in_feats)):
                scale_proj_feats.append(self.projection_layers_global[s][i](in_feats[i][s]))

            past_feats = torch.cat(scale_proj_feats[:-1], dim=1)
            past_feats = self.dpcs[s](past_feats)

            scale_proj_feats = torch.cat([scale_proj_feats[-1], past_feats], dim=1)
            num_channels = scale_proj_feats.shape[1]
            scale_proj_feats, hw_shape = self.patch_embeds[s](scale_proj_feats)
            scale_proj_feats, _ = self.swin_blocks[s](scale_proj_feats, hw_shape, do_downsample=False)
            scale_proj_feats = scale_proj_feats.view(-1, *hw_shape,
                               num_channels).permute(0, 3, 1, 2).contiguous()

            aggregated_feats = torch.cat([in_feats[-1][s], scale_proj_feats], dim=1)
            aggregated_feats = self.deproject_layers[s](aggregated_feats)
            spatio_temporal_feats.append(aggregated_feats)

        frame_outs = {self.forecast_frames[0]: spatio_temporal_feats}
        prev_frame_outs = spatio_temporal_feats

        for i in range(self.forecast_frames[-1]):
            intermediate_feats = []
            for s in self.scales:
                x = self.projection_layers_b[s](prev_frame_outs[s])
                num_channels = x.shape[1]
                x, hw_shape = self.patch_embeds_b[s](x)
                x, _ = self.swin_blocks_b[s](x, hw_shape)
                x = x.view(-1, *hw_shape, num_channels).permute(0, 3, 1, 2).contiguous()
                x = torch.cat([prev_frame_outs[s], x], dim=1)
                x = self.deproject_layers_b[s](x)
                intermediate_feats.append(x)
            prev_frame_outs = intermediate_feats

            if i + 1 in self.forecast_frames:
                frame_outs[i + 1] = intermediate_feats

        return frame_outs


class DPC(torch.nn.Module):
    """Dilated Pyramid Convolution module for multi-scale feature extraction"""

    def __init__(self, in_channels, out_channels, dilations):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = 3
        self.convs = nn.ModuleList()
        dilations = [(1,6), (1,1), (6,21), (18,15), (6,3)]

        if dist.is_initialized():
            BatchNorm = nn.SyncBatchNorm
        else:
            BatchNorm = nn.BatchNorm2d

        for i in range(5):
            padding = dilations[i]
            self.convs.append(nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels=self.in_channels, kernel_size=3,
                         stride=1, padding=padding, dilation=dilations[i], groups=in_channels),
                BatchNorm(self.in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.in_channels, out_channels=self.in_channels, kernel_size=1,
                         stride=1, padding=0),
                BatchNorm(self.in_channels),
                nn.ReLU(inplace=True),
            ))

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels * 5, out_channels=self.out_channels, kernel_size=1,
                     stride=1, padding=0),
            BatchNorm(self.out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.convs[0](x)
        x1 = self.convs[1](x)
        x2 = self.convs[2](x)
        x3 = self.convs[3](x)
        x4 = self.convs[4](x3)
        x = torch.cat([x, x1, x2, x3, x4], dim=1)
        x = self.conv(x)
        return x


class DepthDecoderHead(nn.Module):

    def __init__(self, encoder_name: str, num_ch_enc: ArrayLike, ref_size: Tuple, use_skips: bool = True):
        super().__init__()

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = np.array([32, 64, 128, 256])
        self.scales = range(len(self.num_ch_enc))
        self.ref_size = ref_size
        self.use_skips = use_skips

        self.upconvs_0 = nn.ModuleDict()
        self.upconvs_1 = nn.ModuleDict()
        self.dispconvs = nn.ModuleDict()

        for i in range(3, -1, -1):
            num_ch_in = self.num_ch_enc[i] if i == 3 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.upconvs_0[str(i)] = nn.Sequential(
                nn.Conv2d(int(num_ch_in), int(num_ch_out), 3, stride=1, padding=1),
                nn.ELU(inplace=True))

            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.upconvs_1[str(i)] = nn.Sequential(
                nn.Conv2d(int(num_ch_in), int(num_ch_out), 3, stride=1, padding=1),
                nn.ELU(inplace=True))

        for s in self.scales:
            self.dispconvs[str(s)] = nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(int(self.num_ch_dec[s]), 1, 3)
            )

        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def disp_to_depth(disp: Tensor, min_depth: float = 0.1, max_depth: float = 100) -> Tensor:
        min_disp = 1 / max_depth
        max_disp = 1 / min_depth
        scaled_disp = min_disp + (max_disp - min_disp) * disp
        depth = 1 / scaled_disp
        return depth

    def forward(self,
                in_feats: Tensor,
                return_disparity: bool = False) -> Union[Tensor, Tuple[Tensor, Tensor]]:

        depth_maps, disp_maps = {}, {}
        for i, feats in in_feats.items():
            depth_map, disp_map = self.decoder(feats)
            depth_maps[i] = depth_map
            disp_maps[i] = disp_map

        if return_disparity:
            return depth_maps, disp_maps
        return depth_maps

    def decoder(self, in_feats: Tensor):
        self.outputs = {}
        disp_maps, depth_maps = [], []
        x = in_feats[-1]
        for i in range(3, -1, -1):
            x = self.upconvs_0[str(i)](x)
            x = [F.interpolate(x, scale_factor=2, mode="nearest")]
            if self.use_skips and i > 0:
                x += [in_feats[i - 1]]
            x = torch.cat(x, 1)
            x = self.upconvs_1[str(i)](x)
            if i in self.scales:
                self.outputs[i] = self.sigmoid(self.dispconvs[str(i)](x))
                self.outputs[i] = F.interpolate(self.outputs[i], size=self.ref_size, mode="nearest")
                disp_maps.append(self.outputs[i])
                depth_maps.append(self.disp_to_depth(disp_maps[-1]))

        return depth_maps, disp_maps
