import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image
from skimage.exposure import match_histograms
from torchvision.transforms import Compose, Lambda, Normalize, ToTensor
from torchvision.transforms import functional as F
from yacs.config import CfgNode as CN
from numpy.typing import ArrayLike
import cv2

def prepare_for_network(output: Dict[str, Any], cfg: CN):
    # Convert PIL image to torch.Tensor.
    for offset, img in output['rgb'].items():
        output['rgb'][offset] = ToTensor()(img)
        if cfg.active:
            output['rgb'][offset] = Normalize(mean=cfg.rgb_mean,
                                              std=cfg.rgb_std)(output['rgb'][offset])
    if 'depth' in output:
        for offset, depth in output['depth'].items():
            output['depth'][offset] = ToTensor()(depth)


def augment_data(output: Dict[str, Any], cfg: CN):
    if not cfg.active:
        return

    brightness = None
    contrast = None
    saturation = None
    hue = None
    if cfg.brightness_jitter is not None:
        brightness = (1 - cfg.brightness_jitter, 1 + cfg.brightness_jitter)
    if cfg.contrast_jitter is not None:
        contrast = (1 - cfg.contrast_jitter, 1 + cfg.contrast_jitter)
    if cfg.saturation_jitter is not None:
        saturation = (1 - cfg.saturation_jitter, 1 + cfg.saturation_jitter)
    if cfg.hue_jitter is not None:
        hue = (-cfg.hue_jitter, cfg.hue_jitter)
    color_augmentation = _get_random_color_jitter(brightness, contrast, saturation, hue)

    do_flip = cfg.horizontal_flipping and random.random() > .5
    do_random_rescale = cfg.random_rescaling
    
    if do_random_rescale:
        crop_h = 1024
        crop_w = 2048
        random_scale_factor = random.choice([0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
        original_width, original_height = output['rgb'][0].size
        new_width = int(original_width * random_scale_factor)
        new_height = int(original_height * random_scale_factor)
                
        if new_width >= crop_w and new_height >= crop_h:
            crop_x1 = random.randint(0, new_width - crop_w) # crop size hardcoded for now 
            crop_y1 = random.randint(0, new_height - crop_h) # crop size hardcoded for now
            crop_x2 = crop_x1 + crop_w
            crop_y2 = crop_y1 + crop_h
        else:
            crop_x1 = -10
            crop_y1 = -10
            crop_x2 = crop_w
            crop_y2 = crop_h

        
        # Compute the Gaussian kernel
        size = 6 * cfg.sigma + 3
        x = np.arange(0, size, 1, float)
        y = x[:, np.newaxis]
        x0, y0 = 3 * cfg.sigma + 1, 3 * cfg.sigma + 1
        gaussian = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * cfg.sigma ** 2))

    for key, value in output.items():
        if key == 'rgb':
            for offset, img in value.items():
                if do_flip:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                img = color_augmentation(img)
                if do_random_rescale:
                    img = resize_and_crop(np.array(img), (new_width, new_height), (crop_x1, crop_y1, crop_x2, crop_y2), resample=Image.ANTIALIAS)
                    img = Image.fromarray(img)
                output[key][offset] = img
                
        elif key == 'camera_model':
            if do_flip:
                # Flip principal point horizontally
                img_width = output['rgb'][0].size[0]
                cx = img_width - value[2] - 1
                output[key][2] = cx
                assert do_random_rescale == False, "Random rescaling not supported for camera model"
                
        else:         
            if do_flip:
                if isinstance(output[key], dict):
                    for offset, val in value.items():
                        output[key][offset] = np.flip(val, axis=-1).copy()
                        if key == 'offset':
                            # We have to make sure that x_coords are still correct
                            output[key][offset][1] *= -1
                else:
                    output[key] = np.flip(value, axis=-1).copy()
                    if key == 'offset':
                        # We have to make sure that x_coords are still correct
                        output[key][1] *= -1
            if do_random_rescale:
                if isinstance(output[key], dict):
                    for offset, val in value.items():
                        if 'offset' in key or 'center' in key:
                            continue
                        else:
                            output[key][offset] = resize_and_crop(val, (new_width, new_height), (crop_x1, crop_y1, crop_x2, crop_y2), resample=Image.NEAREST)
                else:
                    if 'offset' in key or 'center' in key:
                        continue
                    else:
                        output[key] = resize_and_crop(value, (new_width, new_height), (crop_x1, crop_y1, crop_x2, crop_y2), resample=Image.NEAREST)

    if do_random_rescale:
        if isinstance(output['instance'], dict):
            for frame, instance in output['instance'].items():
                offset, center, center_weights, offset_weights = resize_instance(instance, output['thing_mask'][frame], cfg.sigma, gaussian)
                output['offset'][frame] = offset
                output['center'][frame] = center
                output['center_weights'][frame] = center_weights
                output['offset_weights'][frame] = offset_weights
        else:
            offset, center, center_weights, offset_weights = resize_instance(output['instance'], output['thing_mask'], cfg.sigma, gaussian)
            output['offset'] = offset
            output['center'] = center
            output['center_weights'] = center_weights
            output['offset_weights'] = offset_weights


def resize_instance(instance_city, thing_mask, sigma, gaussian):
    # Compute center heatmap and (x,y) offsets to the center for each instance
    offset, center = get_offset_center(instance_city, sigma, gaussian)
    # Generate pixel-wise loss weights
    center_weights = np.expand_dims(
        thing_mask, axis=0)
    offset_weights = np.expand_dims(
        thing_mask, axis=0)
    return offset, center, center_weights, offset_weights

def get_offset_center(instance_city: ArrayLike, sigma: Optional[float] = 8,
                          gaussian: Optional[ArrayLike] = None) -> Tuple[ArrayLike, ArrayLike]:
    if gaussian is None:
        size = 6 * sigma + 3
        x = np.arange(0, size, 1, float)
        y = x[:, np.newaxis]
        x0, y0 = 3 * sigma + 1, 3 * sigma + 1
        gaussian = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2))

    height, width = instance_city.shape
    # Compute center heatmap and (x,y) offsets to the center for each instance
    center = np.zeros((1, height, width), dtype=np.float32)
    offset = np.zeros((2, height, width), dtype=np.float32)
    x_coord = np.ones_like(instance_city, dtype=np.float32)
    y_coord = np.ones_like(instance_city, dtype=np.float32)
    x_coord = np.cumsum(x_coord, axis=1) - 1
    y_coord = np.cumsum(y_coord, axis=0) - 1
    inst_id, inst_area = np.unique(instance_city, return_counts=True)

    for instance_id, instance_area in zip(inst_id, inst_area):
        # Skip stuff and unlabeled pixels
        if instance_id == 0  or instance_id == 255:
            continue

        # Find instance center
        mask_index = np.where(instance_city == instance_id)
        center_y, center_x = np.mean(mask_index[0]), np.mean(mask_index[1])

        # Generate heatmap
        y, x = int(np.round(center_y)), int(np.round(center_x))
        # Outside image boundary
        if not 0 <= x < width or not 0 <= y < height:
            continue
        # Upper left
        ul = int(np.round(x - 3 * sigma - 1)), int(np.round(y - 3 * sigma - 1))
        # Bottom right
        br = int(np.round(x + 3 * sigma + 2)), int(np.round(y + 3 * sigma + 2))

        # Update the center heatmap
        c, d = max(0, -ul[0]), min(br[0], width) - ul[0]
        a, b = max(0, -ul[1]), min(br[1], height) - ul[1]
        cc, dd = max(0, ul[0]), min(br[0], width)
        aa, bb = max(0, ul[1]), min(br[1], height)
        center[0, aa:bb, cc:dd] = np.maximum(center[0, aa:bb, cc:dd], gaussian[a:b, c:d])

        # Generate the offset in x and y directions
        offset_y_index = (np.zeros_like(mask_index[0]), mask_index[0], mask_index[1])
        offset_x_index = (np.ones_like(mask_index[0]), mask_index[0], mask_index[1])
        offset[offset_y_index] = center_y - y_coord[mask_index]
        offset[offset_x_index] = center_x - x_coord[mask_index]

    return offset, center
            
def resize_and_crop(tensor, resize_shape, crop_box, resample=Image.NEAREST):
    """
    Resize and crop a tensor using PIL.
    
    :param tensor: Input tensor to resize and crop.
    :param resize_shape: Tuple (width, height) to resize the tensor.
    :param crop_box: Tuple (left, upper, right, lower) defining the crop box.
    :param resample: Resampling filter to use (default is Image.NEAREST).
    :return: Resized and cropped tensor.
    """

    pil_image = Image.fromarray(tensor)

        # Resize the image
    resized_image = pil_image.resize(resize_shape, resample=resample)
    
    # Crop the image
    if crop_box[0] == -10 and crop_box[1] == -10:
            # Calculate the differences in each dimension
        resized_image = np.array(resized_image)
        height_diff = crop_box[3] - resized_image.shape[0]
        width_diff = crop_box[2] - resized_image.shape[1]
    
        # Determine padding for height and width
        # Ensure that the padding is evenly distributed on both sides
        pad_height = (max(height_diff, 0) // 2, max(height_diff, 0) - max(height_diff, 0) // 2)
        pad_width = (max(width_diff, 0) // 2, max(width_diff, 0) - max(width_diff, 0) // 2)
    
    # Apply padding accordingly
    # If the array is 2D, pad in two dimensions, otherwise assume it's 3D and pad the first two dimensions
        if resized_image.ndim == 2:
            cropped_image = np.pad(resized_image, (pad_height, pad_width), mode='constant', constant_values=255)
        elif resized_image.ndim == 3:
            cropped_image = np.pad(resized_image, (pad_height, pad_width, (0, 0)), mode='constant', constant_values=255)
    else:
        cropped_image = resized_image.crop(crop_box)
    
    # Convert PIL image back to tensor
    cropped_tensor = np.array(cropped_image)
    
    return cropped_tensor
    


def transfer_histogram_style(img: Image, reference_img: Image, mode: str) -> Image:
    if mode == 'rgb':
        new_img = match_histograms(np.array(img), np.array(reference_img), channel_axis=-1)
        new_img = Image.fromarray(new_img, mode='RGB')
    elif mode in ['hsv', 'saturation']:
        img_hsv = np.array(img.convert('HSV'))
        reference_img_hsv = np.array(reference_img.convert('HSV'))
        new_img = match_histograms(img_hsv, reference_img_hsv, channel_axis=-1)
        if mode == 'saturation':
            new_img[:, :, 0] = img_hsv[:, :, 0]
            new_img[:, :, 2] = img_hsv[:, :, 2]
        new_img = Image.fromarray(new_img, mode='HSV').convert('RGB')
    elif mode is None:
        new_img = img
    else:
        raise ValueError(f'Unknown histogram transfer mode: {mode}')
    return new_img


# -------------------------------------------------------- #
# Adapted from:
# https://github.com/pytorch/vision/pull/3001#issuecomment-814919958
def _get_random_color_jitter(
        brightness: Optional[Tuple[float, float]] = None,
        contrast: Optional[Tuple[float, float]] = None,
        saturation: Optional[Tuple[float, float]] = None,
        hue: Optional[Tuple[float, float]] = None,
) -> Compose:
    transforms_ = []

    if brightness is not None:
        brightness_factor = random.uniform(brightness[0], brightness[1])
        transforms_.append(Lambda(lambda img: F.adjust_brightness(img, brightness_factor)))
    if contrast is not None:
        contrast_factor = random.uniform(contrast[0], contrast[1])
        transforms_.append(Lambda(lambda img: F.adjust_contrast(img, contrast_factor)))
    if saturation is not None:
        saturation_factor = random.uniform(saturation[0], saturation[1])
        transforms_.append(Lambda(lambda img: F.adjust_saturation(img, saturation_factor)))
    if hue is not None:
        hue_factor = random.uniform(hue[0], hue[1])
        transforms_.append(Lambda(lambda img: F.adjust_hue(img, hue_factor)))

    random.shuffle(transforms_)
    transforms_ = Compose(transforms_)
    return transforms_
