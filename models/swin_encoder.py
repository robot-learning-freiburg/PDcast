
import torch
import torch.nn as nn
from mmcls.models.backbones import SwinTransformer, SwinTransformerV2
from mmcls.models.utils import resize_pos_embed


class SwinTransformerEncoder(SwinTransformer):
    def __init__(self,
                 arch='tiny',
                 img_size=224,
                 patch_size=4, 
                 pad_small_map=True,
                 frozen_stages=-1,
                 out_indices=(0, 1, 2, 3,),
                 pretrained=None,
                 ):

        if pretrained is not None:
            init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        super().__init__(arch=arch, img_size=img_size, patch_size=patch_size, frozen_stages=frozen_stages, pad_small_map=pad_small_map, out_indices=out_indices, drop_path_rate=0.2)
        self.num_ch_enc = self.num_features
        if pretrained is not None:
            self.load_checkpoint(pretrained)
        
    def load_checkpoint(self, pretrained):
        checkpoint = torch.load(pretrained, map_location='cpu')
        original_state_dict = self.state_dict()
        new_state_dict = {}
        prefix = 'backbone.' 
        for key, value in checkpoint.items():
            new_key = key[len(prefix):] if key.startswith(prefix) else key
            if new_key not in original_state_dict:
                print(f"Skipping {new_key} as it does not exist in the model.")
            elif original_state_dict[new_key].size() == value.size():
                new_state_dict[new_key] = value
            else:
                print(f"Skipping {new_key} due to size mismatch.")
                
        self.load_state_dict(new_state_dict, strict=False)
        
    def forward(self, x): 
        x, hw_shape = self.patch_embed(x)
        if self.use_abs_pos_embed:
            x = x + resize_pos_embed(
                self.absolute_pos_embed, self.patch_resolution, hw_shape,
                self.interpolate_mode, self.num_extra_tokens)
        x = self.drop_after_pos(x)

        outs = []
        for i, stage in enumerate(self.stages):
            x, hw_shape = stage(
                x, hw_shape, do_downsample=self.out_after_downsample)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(x)
                out = out.view(-1, *hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs.append(out)
            if stage.downsample is not None and not self.out_after_downsample:
                x, hw_shape = stage.downsample(x, hw_shape)

        return tuple(outs)