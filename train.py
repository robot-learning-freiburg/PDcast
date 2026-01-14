# pylint: disable=wrong-import-position

import argparse
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import distributed
from torch.utils.data import DataLoader
from tqdm import tqdm
from copy import deepcopy

sys.path.append(str(Path(__file__).absolute().parent))

from pdcast.model_setup import gen_models
from eval.meters import AverageMeter, ConfusionMatrixMeter, ConstantMeter
from io_utils import io_utils, logging
from io_utils.visualizations import gen_visualizations, plot_confusion_matrix
from misc import train_utils
from misc.evaluation_utils import depth_dependent_panoptic, print_evaluation_results

parser = argparse.ArgumentParser(description="Train CoDEPS on a given dataset")
parser.add_argument("--run_name", required=True, type=str,
                    help="Name of the run")
parser.add_argument("--project_root_dir", required=True, type=str,
                    help="The root directory of the project")
parser.add_argument("--mode", required=True, type=str,
                    help="'train' the model or 'test' the model?")
parser.add_argument("--eval", action="store_true",
                    help="Do a single validation run")
parser.add_argument("--resume", metavar="FILE", type=str,
                    help="Resume training from given file")
parser.add_argument("--pre_train", type=str, nargs="+",
                    help="Start from the given pre-trained snapshots, overwriting each with the "
                         "next one in the list. Snapshots can be given in the format "
                         "'{module_name}:{path}', where '{module_name} is one of "
                         "'backbone_po_depth', 'depth_head', 'pose_head', 'flow_head', "
                         "'semantic_head', 'instance_head', or 'semantic_head'. In that case only "
                         "that part of the network will be loaded from the snapshot")
parser.add_argument("--freeze_modules", nargs="+", default=[],
                    help="The modules to freeze. Default is empty")
parser.add_argument("--filename_defaults_config", required=True, type=str,
                    help="Path to defaults configuration file")
parser.add_argument("--filename_config", required=True, type=str,
                    help="Path to configuration file")
parser.add_argument("--comment", type=str,
                    help="Comment to add to WandB")
parser.add_argument("--seed", type=int, default=20,
                    help="Seed to initialize 'torch', 'random', and 'numpy'")
parser.add_argument("--debug", type=bool, default=False,
                    help="Should the program run in 'debug' mode?")
parser.add_argument("--no_wandb", action="store_true",
                    help="Disable Weights & Biases logging")
parser.add_argument("--save_results", type=bool, default=False,
                    help="Should we save the evaluation?")
parser.add_argument("--out_dir", type=str, default="./out",
                    help="Folder where to save the evaluation results")
parser.add_argument("--no_pdcq_mode", action="store_true",
                    help="Disable Panoptic Depth Consistency Quality (PDC-Q) evaluation mode (PDC-Q is enabled by default)")
parser.add_argument("--pdcq_thresholds", type=float, nargs="+", default=[0.5, 0.25, 0.10],
                    help="Thresholds for PDC-Q evaluation (default: 0.5 0.25 0.10)")
parser.add_argument("--eval_samples", type=int, default=None,
                    help="Limit number of samples for evaluation (useful for quick testing during release). If None, use all samples.")


def train(model, optimizer, scheduler, dataloader, meters, config, epoch, device,
          wandb_summary, global_step, debug) -> int:
    model.train()

    loss_weights = config.losses.weights
    log_step_interval = config.logging.log_step_interval
    num_epochs = config.train.nof_epochs
    log_train_samples = config.logging.log_train_samples
    if config.dataset.normalization.active:
        rgb_mean = config.dataset.normalization.rgb_mean
        rgb_std = config.dataset.normalization.rgb_std
    else:
        rgb_mean, rgb_std = (0., 0., 0.), (0., 0., 0.)
    img_scale = config.visualization.scale
    if config.dataset.forecast_mode:
        rgb_frame_offsets = config.dataset.offsets
    else:
        rgb_frame_offsets = [0] + [-x for x in sorted(config.dataset.offsets, reverse=True)] + sorted(
        config.dataset.offsets)

    time_meters = {
        "data_time": AverageMeter((), meters["losses"]["loss"].momentum),
        "batch_time": AverageMeter((), meters["losses"]["loss"].momentum)
    }

    data_time = time.time()
    for batch_idx, sample in enumerate(dataloader):
        global_step += 1

        sample_cuda = train_utils.dict_to_cuda(sample, device)

        time_meters["data_time"].update(torch.tensor(time.time() - data_time))
        batch_time = time.time()

        optimizer.zero_grad()
        losses, results, stats = model(sample_cuda, "train", depth_offsets=rgb_frame_offsets)
        if not debug:
            distributed.barrier()

        losses = OrderedDict((k, v.mean()) for k, v in losses.items() if v is not None)
        losses["loss"] = sum(loss_weights[loss_name] * loss
                             for loss_name, loss in losses.items())

        losses["loss"].backward()
        optimizer.step()

        time_meters["batch_time"].update(torch.tensor(time.time() - batch_time))

        with torch.no_grad():
            for loss_name, loss_value in losses.items():
                if loss_value is not None:
                    meters["losses"][loss_name].update(loss_value.cpu())
            for stat_name, stat_value in stats.items():
                if stat_value is not None:
                    meters["metrics"][stat_name].update(stat_value.cpu())

        del losses, stats, sample, sample_cuda

        if (batch_idx + 1) % log_step_interval == 0:
            if wandb_summary is not None:
                logging.log_iter(meters["losses"], None, epoch, num_epochs, batch_idx + 1,
                                 len(dataloader), scheduler.get_last_lr()[0], batch=True)
                logging.log_wandb(wandb_summary,
                                  "train",
                                  meters["losses"],
                                  meters["metrics"],
                                  time_meters,
                                  batch=True,
                                  epoch=epoch,
                                  learning_rate=scheduler.get_last_lr()[0],
                                  global_step=global_step)

        data_time = time.time()
        scheduler.step()

    if wandb_summary is not None:
        logging.log_wandb(wandb_summary,
                          "train",
                          meters["losses"],
                          meters["metrics"],
                          time_meters,
                          batch=False,
                          epoch=epoch,
                          learning_rate=scheduler.get_last_lr()[0],
                          global_step=global_step)

    if log_train_samples:
        logging.log_info("Log training samples.", debug=debug)
        model.eval()
        wandb_vis_dict = {}
        max_vis_count = 5

        log_dataloader = DataLoader(dataloader.dataset,
                                    batch_size=1,
                                    pin_memory=True,
                                    num_workers=1)
        for batch_idx, sample in enumerate(log_dataloader):
            with torch.no_grad():
                sample_cuda = train_utils.dict_to_cuda(sample, device)
                del sample

                do_panoptic_fusion = config.model.make_semantic and config.model.make_instance
                _, results, _ = model(sample_cuda, "eval",
                                      depth_offsets=rgb_frame_offsets,
                                      do_panoptic_fusion=do_panoptic_fusion)

                wandb_vis_dict, max_vis_count = gen_visualizations(sample_cuda, results,
                                                                   wandb_vis_dict, img_scale,
                                                                   rgb_mean, rgb_std, max_vis_count,
                                                                   config.dataset.remove_classes,
                                                                   config.dataset.label_mode)

                del results
                if max_vis_count == 0:
                    break

        if wandb_summary is not None:
            logging.log_wandb_images("train", wandb_vis_dict, wandb_summary, global_step)

        model.train()
        del wandb_vis_dict

    if not debug:
        distributed.barrier()

    torch.cuda.empty_cache()
    return global_step


def validate(model, dataloader, config, epoch, wandb_summary, device, global_step,
             wandb_panel="val", compute_loss=False, print_results=True, debug=False,
             save_results=False, out_dir=None, pdcq_mode=True, pdcq_thresholds=None, eval_samples=None):
    """
    Validation function supporting both standard and PDC-Q evaluation modes.

    Args:
        pdcq_mode: If True, enable Panoptic Depth Consistency Quality evaluation (default: True)
        pdcq_thresholds: List of thresholds for PDC-Q evaluation (default: [0.5, 0.25, 0.10])
        eval_samples: If set, limit evaluation to this many samples (default: None, use all)
    """
    if pdcq_thresholds is None:
        pdcq_thresholds = [0.5, 0.25, 0.10]
    model.eval()

    ignore_classes = config.eval.semantic.ignore_classes
    loss_weights = config.losses.weights
    do_panoptic_fusion = config.model.make_semantic and config.model.make_instance
    do_class_wise_depth_stats = False
    if distributed.is_initialized() and distributed.get_world_size() > 1:
        do_class_wise_depth_stats = False
    log_step_interval = config.logging.log_step_interval
    num_epochs = getattr(config.train, "nof_epochs", 0)
    if config.dataset.normalization.active:
        rgb_mean = config.dataset.normalization.rgb_mean
        rgb_std = config.dataset.normalization.rgb_std
    else:
        rgb_mean, rgb_std = (0., 0., 0.), (0., 0., 0.)
    img_scale = config.visualization.scale
    if config.dataset.forecast_mode:
        rgb_frame_offsets = config.dataset.offsets
    else:
        rgb_frame_offsets = [0] + [-x for x in sorted(config.dataset.offsets, reverse=True)] + sorted(
        config.dataset.offsets)

    if not debug:
        model_acc = model.module
    else:
        model_acc = model

    if model_acc.semantic_algo is not None:
        sem_eval = model_acc.semantic_algo.evaluator
        num_classes = sem_eval.num_classes
    else:
        sem_eval, num_classes = None, 0

    if model_acc.instance_algo is not None and model_acc.semantic_algo is not None:
        if pdcq_mode:
            panoptic_evals = []
            for _ in pdcq_thresholds:
                evaluator = deepcopy(model_acc.instance_algo.evaluator)
                evaluator.reset()
                panoptic_evals.append(evaluator)
            panoptic_eval = None
        else:
            panoptic_eval = model_acc.instance_algo.evaluator
            panoptic_eval.reset()
            panoptic_evals = None
    else:
        panoptic_eval = None
        panoptic_evals = None

    val_meters = {
        "losses": {
            "loss": AverageMeter(()),
            "depth_recon": AverageMeter(()),
            "depth_smth": AverageMeter(()),
            "flow_smth": AverageMeter(()),
            "flow_sparsity": AverageMeter(()),
            "semantic": AverageMeter(()),
            "center": AverageMeter(()),
            "offset": AverageMeter(()),
            "thing_mask": AverageMeter(())
        },
        "metrics": {}
    }

    if not pdcq_mode:
        # Initialize depth metrics for current frame and forecast frames
        depth_metric_names = ["d_abs_rel", "d_a1", "d_a2", "d_a3", "d_rmse", "d_rmse_log", "d_sq_rel"]
        forecast_frames = [1, 2, 3, 5]  # Hardcoded forecast frame indices

        depth_metrics = {}
        # Current frame depth metrics
        for metric_name in depth_metric_names:
            depth_metrics[metric_name] = AverageMeter(())

        # Forecast frame depth metrics
        for frame_idx in forecast_frames:
            for metric_name in depth_metric_names:
                depth_metrics[f"{metric_name}_{frame_idx}"] = AverageMeter(())

        # Add semantic metrics
        depth_metrics.update({
            "sem_conf": ConfusionMatrixMeter(num_classes),
            "sem_miou": ConstantMeter(()),
            "sem_miou_pixels": ConstantMeter(()),
        })

        val_meters["metrics"].update(depth_metrics)

    val_meters["metrics"].update({
        "pdcq_pq": ConstantMeter(()),
        "pdcq_sq": ConstantMeter(()),
        "pdcq_rq": ConstantMeter(()),
        "pdcq_stuff_pq": ConstantMeter(()),
        "pdcq_stuff_sq": ConstantMeter(()),
        "pdcq_stuff_rq": ConstantMeter(()),
        "pdcq_things_pq": ConstantMeter(()),
        "pdcq_things_sq": ConstantMeter(()),
        "pdcq_things_rq": ConstantMeter(())
    })

    if config.dataset.forecast_mode:
        keys = list(val_meters["metrics"].keys())
        for key in keys:
            if key.startswith("pdcq_"):
                if pdcq_mode:
                    for threshold in pdcq_thresholds:
                        val_meters["metrics"][f"{threshold:.2f}_{key}"] = ConstantMeter(())
                    val_meters["metrics"][f"average_{key}"] = ConstantMeter(())
                for forecast_ind in config.dataset.forecast_frames[1:]:
                    if pdcq_mode:
                        for threshold in pdcq_thresholds:
                            val_meters["metrics"][f"{threshold:.2f}_{key}_{forecast_ind}"] = ConstantMeter(())
                        val_meters["metrics"][f"average_{key}_{forecast_ind}"] = ConstantMeter(())
                    else:
                        val_meters["metrics"][f"{key}_{forecast_ind}"] = ConstantMeter(())

            if not pdcq_mode:
                if key.startswith("sem_conf"):
                    for forecast_ind in config.dataset.forecast_frames[1:]:
                        val_meters["metrics"][f"{key}_{forecast_ind}"] = ConfusionMatrixMeter(num_classes)

                if key.startswith("sem_miou"):
                    for forecast_ind in config.dataset.forecast_frames[1:]:
                        val_meters["metrics"][f"{key}_{forecast_ind}"] = ConstantMeter(())

                if key.startswith("sem_miou_pixels"):
                    for forecast_ind in config.dataset.forecast_frames[1:]:
                        val_meters["metrics"][f"{key}_{forecast_ind}"] = ConstantMeter(())

    if do_class_wise_depth_stats and not pdcq_mode:
        for i in range(dataloader.dataset.num_classes):
            val_meters["metrics"][f"d_abs_rel_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_a1_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_a2_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_a3_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_rmse_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_rmse_log_c{i}"] = AverageMeter(())
            val_meters["metrics"][f"d_sq_rel_c{i}"] = AverageMeter(())

    wandb_vis_dict = {}
    max_vis_count = 5

    if print_results:
        num_samples = eval_samples if eval_samples is not None else len(dataloader)
        print("Starting evaluation over %d samples." % num_samples)

    for it, sample in tqdm(enumerate(dataloader), disable=not print_results, total=len(dataloader),
                           desc="Evaluating"):
        if eval_samples is not None and it >= eval_samples:
            break
        with torch.no_grad():
            if pdcq_mode:
                meta_infos = sample.get("meta_infos", None)
            sample_cuda = train_utils.dict_to_cuda(sample, device)

            losses, results, stats = model(sample_cuda, "eval",
                                           depth_offsets=rgb_frame_offsets,
                                           do_panoptic_fusion=do_panoptic_fusion,
                                           do_class_wise_depth_stats=do_class_wise_depth_stats,
                                           sem_ignore_classes=ignore_classes)
            if not debug:
                distributed.barrier()

            if compute_loss:
                losses = OrderedDict((k, v.mean()) for k, v in losses.items() if v is not None)
                losses["loss"] = sum(loss_weights[loss_name] * loss
                                     for loss_name, loss in losses.items())
            else:
                losses = {}

            if not debug:
                for _, val in stats.items():
                    if val is not None:
                        val = val / distributed.get_world_size()
                        distributed.all_reduce(val, distributed.ReduceOp.SUM)

            if not pdcq_mode:
                for loss_name, loss_value in losses.items():
                    if loss_value is not None:
                        val_meters["losses"][loss_name].update(loss_value.cpu())
                for stat_name, stat_value in stats.items():
                    if stat_value is not None and stat_name in val_meters["metrics"]:
                        val_meters["metrics"][stat_name].update(stat_value.cpu())

            if do_panoptic_fusion:
                if isinstance(sample_cuda["semantic"], dict):
                    sample_cuda_semantic = {i:sample_cuda["semantic"][i].clone() for i in sample_cuda["semantic"]}
                    for ignore_class in ignore_classes:
                        for i in sample_cuda_semantic:
                            sample_cuda_semantic[i][sample_cuda["semantic"][i] == ignore_class] = 255
                    pan_img_gt = {}
                    for i in sample_cuda_semantic:
                        pan_img_gt[i] = sample_cuda_semantic[i].to(torch.int32)*1000  + sample_cuda["instance"][i] % 1000
                        pan_img_gt[i][sample_cuda_semantic[i] == 255] = -1
                else:
                    sample_cuda_semantic = sample_cuda["semantic"].clone()
                    for ignore_class in ignore_classes:
                        sample_cuda_semantic[sample_cuda["semantic"] == ignore_class] = 255
                    pan_img_gt = sample_cuda_semantic.to(torch.int32)*1000  + sample_cuda["instance"] % 1000

                if pdcq_mode:
                    panoptic_filtered = depth_dependent_panoptic(
                        deepcopy(results["depth"]),
                        deepcopy(results["panoptic"]),
                        deepcopy(sample_cuda["depth"]),
                        pdcq_thresholds
                    )
                    for evaluator, panoptic_pred in zip(panoptic_evals, panoptic_filtered):
                        evaluator.update(pan_img_gt, panoptic_pred)
                else:
                    panoptic_eval.update(pan_img_gt, results["panoptic"])

            if (it + 1) % log_step_interval == 0 and wandb_summary is not None:
                wandb_vis_dict, max_vis_count = gen_visualizations(sample_cuda, results,
                                                                   wandb_vis_dict, img_scale,
                                                                   rgb_mean, rgb_std, max_vis_count,
                                                                   config.dataset.remove_classes,
                                                                   config.dataset.label_mode,
                                                                   config.visualization.prediction_frames)
            if (it + 1) % log_step_interval == 0:
                if wandb_summary is not None and not print_results:
                    logging.log_iter(val_meters["metrics"], None, epoch, num_epochs, it + 1,
                                     len(dataloader), batch=True)

            del losses, results, stats, sample, sample_cuda

    if sem_eval is not None and not pdcq_mode:
        if config.dataset.forecast_mode:
            for p_i in config.visualization.prediction_frames:
                key_conf = f"sem_conf_{p_i}" if p_i != 0 else "sem_conf"
                key_miou = f"sem_miou_{p_i}" if p_i != 0 else "sem_miou"
                key_miou_pixels = f"sem_miou_pixels_{p_i}" if p_i != 0 else "sem_miou_pixels"
                key_conf_mat = f"conf_mat_{p_i}" if p_i != 0 else "conf_mat"
                sem_conf_mat_filtered = sem_eval.filter_sem_conf_mat(
                    val_meters["metrics"][key_conf].sum, device, debug)
                indices_with_gt = sem_conf_mat_filtered.sum(dim=1) != 0
                sem_miou_score = sem_eval.compute_sem_miou(sem_conf_mat_filtered)[indices_with_gt].mean()
                sem_miou_score_pixels = sem_eval.compute_sem_miou(sem_conf_mat_filtered, True)
                val_meters["metrics"][key_miou].update(sem_miou_score)
                val_meters["metrics"][key_miou_pixels].update(sem_miou_score_pixels)
                wandb_vis_dict[key_conf_mat] = plot_confusion_matrix(sem_conf_mat_filtered,
                                                                config.dataset.remove_classes,
                                                                config.dataset.label_mode)
        else:
            sem_conf_mat_filtered = sem_eval.filter_sem_conf_mat(
                val_meters["metrics"]["sem_conf"].sum, device, debug)
            indices_with_gt = sem_conf_mat_filtered.sum(dim=1) != 0
            sem_miou_score = sem_eval.compute_sem_miou(sem_conf_mat_filtered)[indices_with_gt].mean()
            sem_miou_score_pixels = sem_eval.compute_sem_miou(sem_conf_mat_filtered, True)
            val_meters["metrics"]["sem_miou"].update(sem_miou_score)
            val_meters["metrics"]["sem_miou_pixels"].update(sem_miou_score_pixels)
            wandb_vis_dict["conf_mat"] = plot_confusion_matrix(sem_conf_mat_filtered,
                                                            config.dataset.remove_classes,
                                                            config.dataset.label_mode)

    if pdcq_mode and panoptic_evals is not None:
        if config.dataset.forecast_mode:
            all_panoptic_scores = [evaluator.evaluate() for evaluator in panoptic_evals]

            for threshold, panoptic_scores in zip(pdcq_thresholds, all_panoptic_scores):
                thresh_str = f"{threshold:.2f}_"
                for p_i in panoptic_scores:
                    ext = "" if p_i == 0 else f"_{p_i}"
                    val_meters["metrics"][f"{thresh_str}pdcq_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["pq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["sq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["rq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_stuff_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["pq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_stuff_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["sq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_stuff_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["rq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_things_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["pq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_things_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["sq"]))
                    val_meters["metrics"][f"{thresh_str}pdcq_things_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["rq"]))

            for p_i in all_panoptic_scores[0]:
                ext = "" if p_i == 0 else f"_{p_i}"
                for outer_key, inner_keys in [("All", ["pq", "sq", "rq"]),
                                               ("Stuff", ["pq", "sq", "rq"]),
                                               ("Things", ["pq", "sq", "rq"])]:
                    prefix = "" if outer_key == "All" else f"{outer_key.lower()}_"
                    for inner_key in inner_keys:
                        temp_val = sum(torch.tensor(scores[p_i][outer_key][inner_key])
                                      for scores in all_panoptic_scores) / len(all_panoptic_scores)
                        val_meters["metrics"][f"average_pdcq_{prefix}{inner_key}{ext}"].update(temp_val)
        else:
            panoptic_scores = panoptic_evals[0].evaluate()
            val_meters["metrics"]["pdcq_pq"].update(torch.tensor(panoptic_scores["All"]["pq"]))
            val_meters["metrics"]["pdcq_sq"].update(torch.tensor(panoptic_scores["All"]["sq"]))
            val_meters["metrics"]["pdcq_rq"].update(torch.tensor(panoptic_scores["All"]["rq"]))
            val_meters["metrics"]["pdcq_stuff_pq"].update(torch.tensor(panoptic_scores["Stuff"]["pq"]))
            val_meters["metrics"]["pdcq_stuff_sq"].update(torch.tensor(panoptic_scores["Stuff"]["sq"]))
            val_meters["metrics"]["pdcq_stuff_rq"].update(torch.tensor(panoptic_scores["Stuff"]["rq"]))
            val_meters["metrics"]["pdcq_things_pq"].update(torch.tensor(panoptic_scores["Things"]["pq"]))
            val_meters["metrics"]["pdcq_things_sq"].update(torch.tensor(panoptic_scores["Things"]["sq"]))
            val_meters["metrics"]["pdcq_things_rq"].update(torch.tensor(panoptic_scores["Things"]["rq"]))
    elif panoptic_eval is not None:
        if config.dataset.forecast_mode:
            panoptic_scores = panoptic_eval.evaluate()
            for p_i in panoptic_scores:
                ext = "" if p_i == 0 else f"_{p_i}"
                val_meters["metrics"][f"p_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["pq"]))
                val_meters["metrics"][f"p_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["sq"]))
                val_meters["metrics"][f"p_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["All"]["rq"]))
                val_meters["metrics"][f"p_stuff_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["pq"]))
                val_meters["metrics"][f"p_stuff_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["sq"]))
                val_meters["metrics"][f"p_stuff_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Stuff"]["rq"]))
                val_meters["metrics"][f"p_things_pq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["pq"]))
                val_meters["metrics"][f"p_things_sq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["sq"]))
                val_meters["metrics"][f"p_things_rq{ext}"].update(torch.tensor(panoptic_scores[p_i]["Things"]["rq"]))
        else:
            panoptic_scores = panoptic_eval.evaluate()
            val_meters["metrics"]["p_pq"].update(torch.tensor(panoptic_scores["All"]["pq"]))
            val_meters["metrics"]["p_sq"].update(torch.tensor(panoptic_scores["All"]["sq"]))
            val_meters["metrics"]["p_rq"].update(torch.tensor(panoptic_scores["All"]["rq"]))
            val_meters["metrics"]["p_stuff_pq"].update(torch.tensor(panoptic_scores["Stuff"]["pq"]))
            val_meters["metrics"]["p_stuff_sq"].update(torch.tensor(panoptic_scores["Stuff"]["sq"]))
            val_meters["metrics"]["p_stuff_rq"].update(torch.tensor(panoptic_scores["Stuff"]["rq"]))
            val_meters["metrics"]["p_things_pq"].update(torch.tensor(panoptic_scores["Things"]["pq"]))
            val_meters["metrics"]["p_things_sq"].update(torch.tensor(panoptic_scores["Things"]["sq"]))
            val_meters["metrics"]["p_things_rq"].update(torch.tensor(panoptic_scores["Things"]["rq"]))
    else:
        panoptic_scores = None

    if wandb_summary is not None:
        logging.log_wandb_images(wandb_panel, wandb_vis_dict, wandb_summary, global_step)
        logging.log_wandb(wandb_summary,
                          wandb_panel,
                          val_meters["losses"],
                          val_meters["metrics"],
                          time_meters=None,
                          batch=False,
                          epoch=epoch,
                          learning_rate=None,
                          global_step=global_step)
        if not pdcq_mode:
            logging.log_wandb_depth_class_v2(wandb_summary, wandb_panel, val_meters["metrics"], False,
                                             global_step, config.dataset.remove_classes,
                                             config.dataset.label_mode)
        if panoptic_scores is not None and not pdcq_mode:
            logging.log_wandb_table_panoptic(wandb_panel, panoptic_scores, wandb_summary,
                                             global_step, config.dataset.remove_classes,
                                             config.dataset.label_mode, config.dataset.forecast_mode)

    print_evaluation_results(val_meters, print_results, pdcq_mode)

    torch.cuda.empty_cache()


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not args.debug:
        device_id, device, rank, world_size = train_utils.init_device()
    else:
        print("\033[91m" + "ACTIVE DEBUG MODE" + "\033[0m")
        rank, world_size = 0, 1
        device_id, device = rank, torch.device(rank + 0)

    if not args.debug:
        log_dir, run_dir, saved_models_dir = io_utils.create_run_directories(args, rank)
    else:
        log_dir, run_dir, saved_models_dir = None, None, None

    config = io_utils.gen_config(args)

    if not args.debug and not args.no_wandb:
        wandb_summary = train_utils.init_logging(args, log_dir=log_dir, run_dir=run_dir,
                                                 config=config, init_wandb=rank == 0)
    else:
        wandb_summary = None

    train_dataloader, val_dataloader = train_utils.gen_dataloader(args, config, rank, world_size)

    model = gen_models(config,
                       device=device,
                       stuff_classes=val_dataloader.dataset.stuff_classes,
                       thing_classes=val_dataloader.dataset.thing_classes,
                       ignore_classes=val_dataloader.dataset.ignore_classes +
                                      config.eval.semantic.ignore_classes)

    model = train_utils.freeze_modules(args.freeze_modules, model)
    trainable_params = {name:param for name, param in model.named_parameters() if param.requires_grad}

    assert not (args.resume and args.pre_train), "resume and pre_train are mutually exclusive"
    modules = io_utils.make_modules_list(config)
    if args.resume:
        logging.log_info("Loading checkpoint from %s", args.resume, debug=args.debug)
        checkpoint = io_utils.resume_from_checkpoint(model, args.resume, modules)
    elif args.pre_train:
        logging.log_info("Loading pre-trained model from %s", args.pre_train, debug=args.debug)
        io_utils.pretrained_from_checkpoints(model, args.pre_train, modules, rank)
        checkpoint = None
    else:
        assert not args.eval, "--resume is needed in eval mode"
        checkpoint = None

    model = train_utils.model_to_cuda(config, args, model, device, device_id)
    torch.multiprocessing.set_sharing_strategy("file_system")

    if args.eval:
        validate(model=model,
                 dataloader=val_dataloader,
                 config=config,
                 epoch=0,
                 wandb_summary=wandb_summary,
                 device=device,
                 global_step=0,
                 print_results=True,
                 debug=args.debug,
                 save_results=args.save_results,
                 out_dir=args.out_dir,
                 pdcq_mode=not args.no_pdcq_mode,
                 pdcq_thresholds=args.pdcq_thresholds,
                 eval_samples=args.eval_samples)
        logging.log_info("End of evaluation script!", debug=args.debug)
        if wandb_summary is not None:
            wandb_summary.finish()
        return

    optimizer = train_utils.gen_optimizer(config.train.optimizer, trainable_params)
    scheduler = train_utils.gen_lr_scheduler(config, optimizer)

    if checkpoint is not None:
        torch.set_rng_state(checkpoint["state_dict"]["torch_rng"])
        np.random.set_state(checkpoint["state_dict"]["numpy_rng"])

    momentum = 1. - 1. / len(train_dataloader)
    train_meters = {
        "losses": {
            "loss": AverageMeter((), momentum),
            "depth_recon": AverageMeter((), momentum),
            "depth_smth": AverageMeter((), momentum),
            "flow_smth": AverageMeter((), momentum),
            "flow_sparsity": AverageMeter((), momentum),
            "semantic": AverageMeter((), momentum),
            "semantic_1": AverageMeter((), momentum),
            "semantic_3": AverageMeter((), momentum),
            "semantic_5": AverageMeter((), momentum),
            "center": AverageMeter((), momentum),
            "offset": AverageMeter((), momentum),
            "thing_mask": AverageMeter((), momentum)
        },
        "metrics": {
            "d_abs_rel": AverageMeter(()),
            "d_a1": AverageMeter(()),
            "d_a2": AverageMeter(()),
            "d_a3": AverageMeter(()),
            "d_rmse": AverageMeter(()),
            "d_rmse_log": AverageMeter(()),
            "d_sq_rel": AverageMeter(()),
            "sem_conf": ConfusionMatrixMeter(train_dataloader.dataset.num_classes),
        }
    }

    if args.resume:
        starting_epoch = 0
        global_step = 0
        for type_, meter_type in train_meters.items():
            for name, meter in meter_type.items():
                meter.load_state_dict(checkpoint["state_dict"][f"{type_}_{name}_meter"])
        del checkpoint
    else:
        starting_epoch = 0
        global_step = 0

    if config.dataset.forecast_mode:
        keys = list(train_meters["metrics"].keys())
        for key in keys:
            if key.startswith("sem_conf"):
                for forecast_ind in config.dataset.forecast_frames[1:]:
                    train_meters["metrics"][f"{key}_{forecast_ind}"] = ConfusionMatrixMeter(train_dataloader.dataset.num_classes)

    for epoch in range(starting_epoch, config.train.nof_epochs):
        logging.log_info("Starting epoch %d", epoch, debug=args.debug)

        global_step = train(model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            dataloader=train_dataloader,
                            meters=train_meters,
                            config=config,
                            epoch=epoch,
                            wandb_summary=wandb_summary,
                            device=device,
                            global_step=global_step,
                            debug=args.debug)

        if rank == 0 and (epoch + 1) % config.logging.save_checkpoint_interval == 0:
            snapshot_file = os.path.join(saved_models_dir, f"epoch_{epoch:04d}.pth")
            logging.log_info("Saving snapshot to %s", snapshot_file, debug=args.debug)
            meters_out_dict = {}
            for type_, meter_type in train_meters.items():
                for name, meter in meter_type.items():
                    meters_out_dict[f"{type_}_{name}_meter"] = meter.state_dict()

            io_utils.save_checkpoint(snapshot_file,
                                    config,
                                    epoch,
                                    global_step,
                                    model.module.get_state_dict(),
                                    optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(),
                                    torch_rng=torch.get_rng_state(),
                                    numpy_rng=np.random.get_state(),
                                    **meters_out_dict)

        if (epoch + 1) % config.logging.val_epoch_interval == 0:
            logging.log_info("Validating epoch %d", epoch, debug=args.debug)
            validate(model=model,
                     dataloader=val_dataloader,
                     config=config,
                     epoch=epoch,
                     wandb_summary=wandb_summary,
                     device=device,
                     global_step=global_step,
                     debug=args.debug,
                     pdcq_mode=not args.no_pdcq_mode,
                     pdcq_thresholds=args.pdcq_thresholds,
                     eval_samples=args.eval_samples)

    logging.log_info("End of training script!", debug=args.debug)
    if wandb_summary is not None:
        wandb_summary.finish()


if __name__ == "__main__":
    main(parser.parse_args())
