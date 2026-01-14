import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from numpy.typing import ArrayLike
from PIL import Image
from tqdm import tqdm
from yacs.config import CfgNode as CN

from datasets.dataset import Dataset
from datasets.preprocessing import augment_data, prepare_for_network
from misc import CameraModel
import json
import os


class CityscapesDVPSFC(Dataset):
    def __init__(
            self,
            mode: str,
            cfg: CN,
            return_depth: bool = False,
            return_only_rgb: bool = False,
            label_mode: str = "codeps",
    ):
        super().__init__("cityscapes_dvps_fc", ["train", "val"], mode, cfg, return_depth, return_only_rgb,
                         label_mode)
        
        self.forecast_mode = cfg.forecast_mode
        self.with_panoptic = cfg.with_panoptic
        self.forecast_frames = cfg.forecast_frames
        if self.forecast_mode:
            self.offsets = cfg.offsets
        self.frame_paths = self._get_frames()
        if self.return_only_rgb:
            self.frame_paths = self._get_frames_only_rgb()

    def _get_frames(self) -> List[Dict[str, Path]]:
        """Gather the paths of the image, annotation, and camera intrinsics files
        Returns
        -------
        frames : list of dictionaries
            List containing the file paths of the RGB image, the semantic and instance annotations,
            and the camera intrinsics
        """
        all_files = os.listdir(os.path.join(self.path_base, self.mode))
        main_ext = "_leftImg8bit.png"
        extensions = ["_gtFine_instanceTrainIds.png", "_depth.png"]
        image_files = sorted([file for file in all_files if file.endswith(main_ext)])
        seq_lists = [image_files[i:i + 6] for i in range(0, len(image_files), 6)]
        
        frames = []
        for img_seq in tqdm(seq_lists, desc=f"Collect Cityscapes frames [{self.mode}]"):
            rgb = {}
            semantic = {}
            disparity = {}
            for i, img in enumerate(img_seq):
                rgb[i-3] = img
                semantic[i-3] = img.replace(main_ext, extensions[0])
                disparity[i-3] = img.replace(main_ext, extensions[1])
            instance = semantic
            camera = None
            frames.append({
                "rgb": rgb,
                "semantic": semantic,
                "instance": instance,
                "camera": camera,
                "disparity": disparity
            })

        if self.label_mode != "forecast":
            np.random.shuffle(frames)  
            
        return frames

    def _get_frames_only_rgb(self) -> List[Dict[str, Path]]:
        """Gather the paths of the image files if only the RGB images should be returned
        For instance, when training depth only (unsupervised), we can exploit the full sequences
        instead of only the image tuples where there are semantic annotations for the center image.
        """
        frames = []
        max_offset = max(self.offsets)
        with tqdm(desc="Collect Cityscapes RGB frames") as pbar:
            for frame in self.frame_paths:
                image = frame["rgb"]
                center_number = image.stem.split("_")[2]
                number_digits = len(center_number)
                sequence_files = []
                i = -1
                while True:
                    offset_number = int(center_number) + i
                    offset_frame_path = image.parent / image.name.replace(
                        center_number, str(offset_number).zfill(number_digits))
                    if offset_frame_path.exists():
                        sequence_files.append(offset_frame_path)
                        i -= 1
                    else:
                        break
                i = 1
                while True:
                    offset_number = int(center_number) + i
                    offset_frame_path = image.parent / image.name.replace(
                        center_number, str(offset_number).zfill(number_digits))
                    if offset_frame_path.exists():
                        sequence_files.append(offset_frame_path)
                        i += 1
                    else:
                        break
                sequence_files.sort()
                # Remove frames such that the offset images will not be out of range
                sequence_files = sequence_files[max_offset:-max_offset]
                for file in sequence_files:
                    disparity = None
                    if self.return_depth:
                        disparity = Path(str(file).replace("leftImg8bit", "disparity"))
                        assert disparity.exists(), f"File does not exist: {disparity}"
                    frames.append({"rgb": file, "camera": frame["camera"], "disparity": disparity})
                    pbar.update(1)
        return frames
    
    @property
    def stuff_classes(self) -> List[int]:
        if self.label_mode == "codeps":
            class_list = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        elif self.label_mode == "forecast":
            class_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        elif self.label_mode == "cityscapes":
            class_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        else:
            assert False, f"Unsupported label mode: {self.label_mode}"
        count = 0
        for cls in self.remove_classes:
            if cls in class_list:
                count += 1
        class_list = class_list[:-count] if count > 0 else class_list
        return class_list

    @property
    def thing_classes(self) -> List[int]:
        if self.label_mode == "codeps":
            class_list = [9, 10, 11, 12, 13]
        elif self.label_mode == "forecast":
            class_list = [11, 12, 13, 14, 15, 16, 17, 18]
        elif self.label_mode == "cityscapes":
            class_list = [11, 12, 13, 14, 15, 16, 17, 18]
        else:
            assert False, f"Unsupported label mode: {self.label_mode}"
        count_thing = 0
        count_stuff = 0
        for cls in self.remove_classes:
            if cls in class_list:
                count_thing += 1
            else:
                count_stuff += 1

        class_list = [elem - count_stuff for elem in class_list]
        class_list = class_list[:-count_thing] if count_thing > 0 else class_list
        return class_list    

    def __getitem__(self, index: int, do_network_preparation: bool = True,
                    do_augmentation: bool = True, return_only_rgb: bool = False) -> Dict[str, Any]:
        """Collect all data for a single sample
        Parameters
        ----------
        index : int
            Will return the data sample with this index
        Returns
        -------
        output : dict
            The output contains the following data:
            1) RGB images: center and offset images (3, H, W)
            2) semantic annotations (H, W)
            3) loss weight for semantic prediction defined by instance size
            4) center heatmap of the instances (1, H, W)
            5) (x,y) offsets to the center of the instances (2, H, W)
            6) loss weights for the center heatmap and the (x,y) offsets (H, W)
            7) camera intrinsics
            8) GT depth map
        """

        # Read center and offset images
        image_path = self.path_base / self.mode / Path(self.frame_paths[index]["rgb"][0])
        meta_path = image_path
        image = Image.open(image_path).convert("RGB")
        image_size = image.size
        images = {0: self.resize(image)}
        for offset in self.offsets:
            if offset == 0:
                continue
            # Since the semantic annotations do not start at the beginning of a sequence and end
            #  earlier, using the following sequence, we will not access images from another
            
            #     center_number,
            offset_frame_path = self.path_base / self.mode / Path(self.frame_paths[index]["rgb"][offset])
            images[offset] = self.resize(Image.open(offset_frame_path).convert("RGB"))
            
        # For now do not do any camera support --------------------------------------------

        # Read camera intrinsics of the scene and rescale to the desired output image size
        height, width = self.image_size

        # -----------------------------------------------------------------------------------
        output = {
            "rgb": images,
        }

        if not (self.return_only_rgb or return_only_rgb):

            if self.forecast_mode and self.with_panoptic:
                semantic, semantic_eval, semantic_weights, center, center_weights, offset, offset_weights, thing_mask, instance = {}, {}, {}, {}, {}, {}, {}, {}, {}
                for key, instance_path in self.frame_paths[index]["instance"].items():
                    key = int(key)
                    if key in self.forecast_frames:
                        semantic_, semantic_eval_, semantic_weights_, center_, center_weights_, offset_, offset_weights_, thing_mask_, instance_ = self._get_panoptic_data(self.path_base / self.mode / instance_path, image_size)
                        semantic[key] = semantic_
                        semantic_eval[key] = semantic_eval_
                        semantic_weights[key] = semantic_weights_
                        center[key] = center_
                        center_weights[key] = center_weights_
                        offset[key] = offset_
                        offset_weights[key] = offset_weights_
                        thing_mask[key] = thing_mask_.astype(np.uint8)
                        instance[key] = instance_.astype(np.int32)
                
                output.update({
                    "semantic": semantic,
                    "semantic_eval": semantic_eval,
                    "semantic_weights": semantic_weights,
                    "center": center,
                    "center_weights": center_weights,
                    "offset": offset,
                    "offset_weights": offset_weights,
                    "thing_mask": thing_mask,
                    "instance": instance,
                })
                
            else:

                # Read semantic map
                semantic_path = self.frame_paths[index]["semantic"]
                semantic = cv2.imread(str(semantic_path), cv2.IMREAD_GRAYSCALE)  # 8-bit
                semantic = cv2.resize(semantic,
                                    list(reversed(self.image_size)),
                                    interpolation=cv2.INTER_NEAREST)

                # Read instance and convert to center heatmap and offset map
                instance_path = self.frame_paths[index]["instance"]
                instance = cv2.imread(str(instance_path), cv2.IMREAD_ANYDEPTH)  # 16-bit
                instance = cv2.resize(instance,
                                    list(reversed(self.image_size)),
                                    interpolation=cv2.INTER_NEAREST)


                # Convert to Cityscapes labels
                semantic_city = self._convert_semantics(semantic)

                class_instance = instance - semantic * 1000
                thing_mask = self._make_thing_mask(semantic_city, as_bool=True)
                instance_msk = thing_mask.copy()
                # Remove iscrowd instances
                instance_msk[instance < 1000] = False
                instance_city = np.zeros_like(instance, dtype=np.uint16)
                instance_city[instance_msk] = semantic_city[instance_msk] * 1000 + class_instance[
                    instance_msk]

                # Generate semantic_weights map by instance mask size
                semantic_weights = np.ones_like(instance_city, dtype=np.uint8)
                semantic_weights[semantic_city == 255] = 0

                # Set the semantic weights by instance mask size
                full_res_h, full_res_w = image_size[1], image_size[0]
                small_instance_area = self.small_instance_area_full_res * (height / full_res_h) * (
                        width / full_res_w)

                inst_id, inst_area = np.unique(instance_city, return_counts=True)

                for instance_id, instance_area in zip(inst_id, inst_area):
                    # Skip stuff pixels
                    if instance_id == 0:
                        continue
                    if instance_area < small_instance_area:
                        semantic_weights[instance_city == instance_id] = self.small_instance_weight

                offset, center = self.get_offset_center(instance_city, self.sigma, self.gaussian)

                # Generate pixel-wise loss weights
                center_weights = np.ones_like(center, dtype=np.uint8)
                center_weights[0][semantic_city == 255] = 0
                instance_msk_int = instance_msk.astype(np.uint8)
                offset_weights = np.expand_dims(instance_msk_int, axis=0)

                output.update({
                    "semantic": semantic_city,
                    "semantic_weights": semantic_weights,
                    "center": center,
                    "center_weights": center_weights,
                    "offset": offset,
                    "offset_weights": offset_weights,
                    "thing_mask": thing_mask.astype(np.uint8),
                    "instance": instance_city.astype(np.int32),
                })

        # Read the disparity and convert to depth
        if self.return_depth:
            depths = {}
            for key, disparity_path in self.frame_paths[index]["disparity"].items():
                key = int(key)
                if key in self.forecast_frames:

                    depth_path = self.path_base / self.mode / disparity_path
                    depths[key] = self._get_depth(depth_path, image_size)

            # # Reconstruct the value of the raw data
            output["depth"] = depths

        if do_augmentation and not self.label_mode == "forecast":
            augment_data(output, self.augmentation_cfg)

        if self.label_mode == "forecast":
            depths = {}
            for key, disparity_path in self.frame_paths[index]["disparity"].items():
                key = int(key)
                if key in self.forecast_frames:

                    depth_path = self.path_base / self.mode / disparity_path
                    depths[key] = self._get_depth(depth_path, image_size)
                
            output["depth"] = depths

        if do_network_preparation:
            prepare_for_network(output, self.normalization_cfg)
        output["meta_infos"] = {"img_info":str(meta_path)}
        return output

    def _get_panoptic_data(self, instance_path, image_size):
    
        # Read instance and convert to center heatmap and offset map
        instance = cv2.imread(str(instance_path), cv2.IMREAD_UNCHANGED)  # 16-bit
        instance = cv2.resize(instance,
                                list(reversed(self.image_size)),
                                interpolation=cv2.INTER_NEAREST)
        semantic = instance // 1000
        semantic[semantic == 32] = 255
        semantic = np.uint8(semantic)

        # Convert to Cityscapes labels
        # Don't need this as data is already in cityscapes train id format
        semantic_city = semantic

        not_instance_mask = np.logical_or(instance < 11000, instance == 32000)
        instance[not_instance_mask] = 0
        instance_mask = instance >= 11000
        instance[instance_mask] = instance[instance_mask] % 1000 + 1
        class_instance = instance
        thing_mask = self._make_thing_mask(semantic_city, as_bool=True)
        instance_city = np.zeros_like(instance, dtype=np.uint16)
        instance_city[
            thing_mask] = semantic_city[thing_mask] * 1000 + class_instance[thing_mask]

        # Generate semantic_weights map by instance mask size
        semantic_weights = np.ones_like(instance_city, dtype=np.uint8)
        semantic_weights[semantic_city == 255] = 0

        semantic_eval = semantic_city.copy()

        # Set the semantic weights by instance mask size
        height, width = self.image_size
        full_res_h, full_res_w = image_size[1], image_size[0]
        small_instance_area = self.small_instance_area_full_res * (height / full_res_h) * (
               width / full_res_w)

        inst_id, inst_area = np.unique(instance_city, return_counts=True)
        for instance_id, instance_area in zip(inst_id, inst_area):
            # Skip stuff pixels
            if instance_id == 0:
                continue

            if instance_area < small_instance_area:
                semantic_weights[instance_city == instance_id] = self.small_instance_weight

            # For evaluation, remove very small instances
        offset, center = self.get_offset_center(instance_city, self.sigma, self.gaussian)

        # Generate pixel-wise loss weights
        center_weights = np.expand_dims(
            self._make_thing_mask(semantic_city), axis=0)
        offset_weights = np.expand_dims(
            self._make_thing_mask(semantic_city), axis=0)
        return semantic_city, semantic_eval, semantic_weights, center, center_weights, offset, offset_weights, thing_mask, instance_city


    def _get_depth(self, depth_path, image_size):
        depth = cv2.imread(str(depth_path),
                           cv2.IMREAD_UNCHANGED).astype(np.float32)  # 16-bit
        depth[depth > 0] = (depth[depth > 0] - 1) / 256  # According to README, Returns depth in meters
        depth = cv2.resize(depth,
                                    list(reversed(self.image_size)),
                                    interpolation=cv2.INTER_NEAREST)
        return depth

    def _convert_semantics(self, semantic: ArrayLike) -> ArrayLike:
        if self.label_mode == "cityscapes":
            mapping_list = [
                (7, 0),  # road
                (8, 1),  # sidewalk
                (11, 2),  # building
                (12, 3),  # wall
                (13, 4),  # fence
                (17, 5),  # pole
                (19, 6),  # traffic light
                (20, 7),  # traffic sign
                (21, 8),  # vegetation
                (22, 9),  # terrain
                (23, 10),  # sky
                (24, 11),  # person
                (25, 12),  # rider
                (26, 13),  # car
                (27, 14),  # truck
                (28, 15),  # bus
                (31, 16),  # train
                (32, 17),  # motorcycle
                (33, 18),  # bicycle
            ]
        elif self.label_mode == "codeps":
            mapping_list = [
                (7, 0),  # road
                (8, 1),  # sidewalk
                (11, 2),  # building
                (12, 2),  # wall -> building
                (13, 3),  # fence
                (17, 4),  # pole
                (20, 5),  # traffic sign
                (21, 6),  # vegetation
                (22, 7),  # terrain
                (23, 8),  # sky
                (24, 9),  # person
                (25, 10),  # rider
                (26, 11),  # car
                (27, 12),  # truck
                (32, 13),  # motorcycle -> two-wheeler
                (33, 13),  # bicycle -> two-wheeler
            ]
        elif self.label_mode == "forecast":
            mapping_list = [
                (7, 0),  # road
                (8, 1),  # sidewalk
                (11, 2),  # building
                (12, 3),  # wall
                (13, 4),  # fence
                (17, 5),  # pole
                (19, 6),  # traffic light
                (20, 7),  # traffic sign
                (21, 8),  # vegetation
                (22, 9),  # terrain
                (23, 10),  # sky
                (24, 11),  # person
                (25, 12),  # rider
                (26, 13),  # car
                (27, 14),  # truck
                (28, 15),  # bus
                (31, 16),  # train
                (32, 17),  # motorcycle
                (33, 18),  # bicycle
            ]
        else:
            raise ValueError(f"Unsupported label mode: {self.label_mode}")

        # Remove classes as specified in the config file
        mapping_list = self._rm_classes_mapping(self.remove_classes, mapping_list)

        semantic_out = 255 * np.ones_like(semantic, dtype=np.uint8)
        for mapping in mapping_list:
            semantic_out[semantic == mapping[0]] = mapping[1]
        return semantic_out
