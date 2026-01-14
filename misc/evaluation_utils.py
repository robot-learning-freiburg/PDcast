"""
Evaluation utilities for CoDEPS training.

This module contains utility functions for evaluation metrics and
depth-dependent panoptic quality (PDC-Q) computation.
"""

from copy import deepcopy
import torch


def depth_dependent_panoptic(depth, panoptic, depth_gt_all, thresholds, use_gt_scale=True):
    """
    Apply depth-dependent filtering to panoptic predictions for PDC-Q evaluation.

    Args:
        depth: Predicted depth maps
        panoptic: Predicted panoptic segmentations
        depth_gt_all: Ground truth depth maps
        thresholds: List of depth error thresholds for evaluation
        use_gt_scale: Whether to use ground truth for scale alignment

    Returns:
        List of panoptic predictions filtered at different thresholds
    """
    min_depth = 0.1
    max_depth = 80.0

    panoptic_filtered = [deepcopy(panoptic) for _ in thresholds]

    for key in depth:
        depth_pred = depth[key][0].detach()
        depth_gt = depth_gt_all[key]

        mask = depth_gt > 0
        for b in range(depth_pred.shape[0]):
            gt, pred = depth_gt[b][mask[b]], depth_pred[b][mask[b]]
            if use_gt_scale:
                ratio = gt.median() / pred.median()
                pred *= ratio

            gt = torch.clamp(gt, min_depth, max_depth)
            pred = torch.clamp(pred, min_depth, max_depth)

            for i, threshold in enumerate(thresholds):
                ignore_mask = (torch.abs(gt - pred) / gt) > threshold
                depth_masked_panoptic = panoptic_filtered[i][key][b].clone()[mask[b].squeeze(0)]
                depth_masked_panoptic[ignore_mask] = -1
                panoptic_filtered[i][key][b][mask[b].squeeze(0)] = depth_masked_panoptic

    return panoptic_filtered


def format_metric_name(metric_name):
    """
    Format metric names for display, converting internal names to publication-ready format.

    Main conversions:
    - average_pdcq_pq -> PDC-Q (current frame)
    - average_pdcq_pq_1 -> PDC-Q Δ1 (future frame 1)
    - average_pdcq_pq_3 -> PDC-Q Δ3 (future frame 3)
    - average_pdcq_pq_5 -> PDC-Q Δ5 (future frame 5)

    Args:
        metric_name: Internal metric name

    Returns:
        Formatted metric name for display
    """
    # PDC-Q metric renaming (average_pdcq_pq metrics)
    if metric_name == "average_pdcq_pq":
        return "PDC-Q"
    elif metric_name == "average_pdcq_pq_1":
        return "PDC-Q Δ1"
    elif metric_name == "average_pdcq_pq_3":
        return "PDC-Q Δ3"
    elif metric_name == "average_pdcq_pq_5":
        return "PDC-Q Δ5"

    # Keep other metrics as-is
    return metric_name


def print_evaluation_results(val_meters, print_results=True, pdcq_mode=True):
    """
    Print evaluation results with formatted metric names.

    Args:
        val_meters: Dictionary containing validation meters
        print_results: Whether to print results
        pdcq_mode: If True, only print main PDC-Q metrics (Δ1, Δ3, Δ5)
    """
    if not print_results:
        return

    from eval.meters import ConfusionMatrixMeter

    print("-" * 20)
    keys = sorted(list(val_meters["metrics"].keys()))

    # In PDC-Q mode, only show the main averaged metrics for forecast frames
    if pdcq_mode:
        # Filter to show only: average_pdcq_pq_1, average_pdcq_pq_3, average_pdcq_pq_5
        main_pdcq_metrics = ["average_pdcq_pq_1", "average_pdcq_pq_3", "average_pdcq_pq_5"]
        keys = [k for k in keys if k in main_pdcq_metrics]

    for k in keys:
        v = val_meters["metrics"][k]
        if "_c" in k:
            continue
        v_ = v.iou.mean().item() if isinstance(v, ConfusionMatrixMeter) else v.mean.item()
        display_name = format_metric_name(k)
        print(f"{display_name:30} = {v_:>6.3f}")
    print("-" * 20)
