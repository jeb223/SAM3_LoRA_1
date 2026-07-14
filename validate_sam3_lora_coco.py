#!/usr/bin/env python3
"""
COCO2017-specific validation entrypoint for SAM3 LoRA.

This keeps validate_sam3_lora.py unchanged and adds:
  - default COCO config path
  - default val_data_dir from training.data_dir/valid
  - default weights from output.output_dir/best_lora_weights.pt
  - compatibility with uncompressed COCO RLE masks
"""

import argparse
import collections
import contextlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import yaml
from tqdm import tqdm

import validate_sam3_lora as base


_ORIGINAL_MASK_DECODE = base.mask_utils.decode
_ORIGINAL_FR_PY_OBJECTS = base.mask_utils.frPyObjects
_ORIGINAL_DATALOADER = base.DataLoader
_ORIGINAL_DEFAULTDICT = base.defaultdict
_ORIGINAL_CONVERT_288 = base.convert_predictions_to_coco_format
_ORIGINAL_CONVERT_ORIGINAL_RES = base.convert_predictions_to_coco_format_original_res


def decode_coco_mask(segmentation):
    """Decode compressed and uncompressed COCO RLE masks."""
    if (
        isinstance(segmentation, dict)
        and isinstance(segmentation.get("counts"), list)
        and "size" in segmentation
    ):
        height, width = segmentation["size"]
        segmentation = _ORIGINAL_FR_PY_OBJECTS(segmentation, height, width)
    return _ORIGINAL_MASK_DECODE(segmentation)


base.mask_utils.decode = decode_coco_mask


class NullInnerDict:
    def get(self, key, default=None):
        return default

    def __setitem__(self, key, value):
        return None


class NullSemanticProbMaps(dict):
    """Drop semantic-head dense probability maps instead of caching them."""

    _inner = NullInnerDict()

    def __getitem__(self, key):
        return self._inner

    def get(self, key, default=None):
        return default


class LowMemoryValidationPatch:
    def __init__(
        self,
        num_workers=None,
        pin_memory=None,
        keep_semantic_head_cache=False,
        max_detections_per_query=100,
    ):
        self.num_workers = None if num_workers is None else int(num_workers)
        self.pin_memory = None if pin_memory is None else bool(pin_memory)
        self.keep_semantic_head_cache = bool(keep_semantic_head_cache)
        self.max_detections_per_query = int(max_detections_per_query)

    def dataloader(self, *args, **kwargs):
        if self.num_workers is not None:
            kwargs["num_workers"] = self.num_workers
        if self.pin_memory is not None:
            kwargs["pin_memory"] = self.pin_memory
        if kwargs.get("num_workers", None) == 0:
            kwargs.pop("prefetch_factor", None)
            kwargs.pop("persistent_workers", None)
        return _ORIGINAL_DATALOADER(*args, **kwargs)

    def defaultdict(self, default_factory=None, *args, **kwargs):
        if default_factory is dict and not self.keep_semantic_head_cache:
            return NullSemanticProbMaps()
        return collections.defaultdict(default_factory, *args, **kwargs)

    def convert_288(self, *args, **kwargs):
        kwargs["max_detections"] = min(
            int(kwargs.get("max_detections", 100)),
            self.max_detections_per_query,
        )
        return _ORIGINAL_CONVERT_288(*args, **kwargs)

    def convert_original_res(self, *args, **kwargs):
        kwargs["max_detections"] = min(
            int(kwargs.get("max_detections", 100)),
            self.max_detections_per_query,
        )
        return _ORIGINAL_CONVERT_ORIGINAL_RES(*args, **kwargs)

    def __enter__(self):
        base.DataLoader = self.dataloader
        base.defaultdict = self.defaultdict
        base.convert_predictions_to_coco_format = self.convert_288
        base.convert_predictions_to_coco_format_original_res = self.convert_original_res
        return self

    def __exit__(self, exc_type, exc, tb):
        base.DataLoader = _ORIGINAL_DATALOADER
        base.defaultdict = _ORIGINAL_DEFAULTDICT
        base.convert_predictions_to_coco_format = _ORIGINAL_CONVERT_288
        base.convert_predictions_to_coco_format_original_res = _ORIGINAL_CONVERT_ORIGINAL_RES
        return False


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_val_data_dir(config):
    data_dir = config.get("training", {}).get("data_dir")
    if not data_dir:
        raise ValueError("training.data_dir is required when --val_data_dir is omitted")
    return str(Path(data_dir) / "valid")


def default_weights_path(config):
    output_dir = config.get("output", {}).get("output_dir")
    if not output_dir:
        raise ValueError("output.output_dir is required when --weights is omitted")

    output_dir = Path(output_dir)
    best_path = output_dir / "best_lora_weights.pt"
    last_path = output_dir / "last_lora_weights.pt"

    if best_path.exists():
        return str(best_path)
    if last_path.exists():
        return str(last_path)
    return str(best_path)


@contextlib.contextmanager
def validation_config_path(config_path, config, batch_size):
    if batch_size is None:
        yield config_path
        return

    patched = dict(config)
    patched["training"] = dict(config.get("training", {}))
    patched["training"]["batch_size"] = int(batch_size)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            suffix=".yaml",
            prefix="sam3_coco_val_",
            delete=False,
            encoding="utf-8",
        ) as f:
            yaml.safe_dump(patched, f, sort_keys=False)
            tmp_path = f.name
        yield tmp_path
    finally:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class DirectCOCODataset(base.COCOSegmentDataset):
    """COCO dataset that reads directly from a split directory."""

    def __init__(self, data_dir, query_mode="all_categories", category_chunk_size=None):
        if query_mode not in {"all_categories", "gt_categories"}:
            raise ValueError(
                "query_mode must be one of {'all_categories', 'gt_categories'}"
            )
        self.data_dir = Path(data_dir)
        self.split_dir = self.data_dir
        self.query_mode = query_mode

        ann_file = self.split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")

        with open(ann_file, "r", encoding="utf-8") as f:
            self.coco_data = json.load(f)

        self.images = {img["id"]: img for img in self.coco_data["images"]}
        self.image_ids = sorted(list(self.images.keys()))

        self.img_to_anns = {}
        for ann in self.coco_data["annotations"]:
            img_id = ann["image_id"]
            self.img_to_anns.setdefault(img_id, []).append(ann)

        self.categories = {cat["id"]: cat["name"] for cat in self.coco_data["categories"]}
        self.sorted_category_ids = sorted(int(cat_id) for cat_id in self.categories.keys())
        if category_chunk_size is None or int(category_chunk_size) <= 0:
            self.category_chunk_size = len(self.sorted_category_ids)
        else:
            self.category_chunk_size = int(category_chunk_size)
        self.category_chunks = [
            self.sorted_category_ids[i:i + self.category_chunk_size]
            for i in range(0, len(self.sorted_category_ids), self.category_chunk_size)
        ] or [[]]
        print(f"Loaded COCO dataset from {data_dir}")
        print(f"  Images: {len(self.image_ids)}")
        print(f"  Annotations: {len(self.coco_data['annotations'])}")
        print(f"  Categories: {self.categories}")
        print(f"  Query mode: {self.query_mode}")
        if self.query_mode == "all_categories":
            print(
                f"  Category chunks: {len(self.category_chunks)} "
                f"(chunk size={self.category_chunk_size})"
            )

        self.resolution = 1008
        self.transform = base.v2.Compose(
            [
                base.v2.ToImage(),
                base.v2.ToDtype(torch.float32, scale=True),
                base.v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )


class JsonArrayWriter:
    """Write a large JSON array incrementally."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", encoding="utf-8")
        self.file.write("[")
        self.first = True
        self.count = 0

    def write_many(self, items):
        for item in items:
            if not self.first:
                self.file.write(",")
            json.dump(item, self.file, separators=(",", ":"))
            self.first = False
            self.count += 1

    def close(self):
        if not self.file.closed:
            self.file.write("]")
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class SemanticConfusionAccumulator:
    """Streaming version of the semantic mIoU/F1 computation used by validation."""

    def __init__(self, coco_gt_dict):
        categories = coco_gt_dict.get("categories", [])
        self.sorted_cat_ids = sorted(int(cat["id"]) for cat in categories)
        self.cat_id_to_index = {
            cat_id: idx + 1 for idx, cat_id in enumerate(self.sorted_cat_ids)
        }
        self.num_labels = len(self.sorted_cat_ids) + 1
        self.images_by_id = {
            int(img["id"]): img for img in coco_gt_dict.get("images", [])
        }
        self.gt_by_image = collections.defaultdict(list)
        for ann in coco_gt_dict.get("annotations", []):
            self.gt_by_image[int(ann["image_id"])].append(ann)
        self.confusion = np.zeros((self.num_labels, self.num_labels), dtype=np.int64)

    def _gt_semantic(self, image_id):
        image_info = self.images_by_id[int(image_id)]
        height = int(image_info["height"])
        width = int(image_info["width"])
        gt_semantic = np.zeros((height, width), dtype=np.int32)

        for ann in self.gt_by_image.get(int(image_id), []):
            cat_id = int(ann["category_id"])
            if cat_id not in self.cat_id_to_index or "segmentation" not in ann:
                continue
            mask = base.mask_utils.decode(ann["segmentation"])
            if mask.ndim == 3:
                mask = mask[..., 0]
            gt_semantic[mask.astype(bool)] = self.cat_id_to_index[cat_id]

        return gt_semantic

    def _add_confusion(self, gt_semantic, pred_semantic):
        combined = self.num_labels * gt_semantic.reshape(-1) + pred_semantic.reshape(-1)
        self.confusion += np.bincount(
            combined,
            minlength=self.num_labels * self.num_labels,
        ).reshape(self.num_labels, self.num_labels)

    def update_from_predictions(self, image_ids, coco_predictions):
        pred_by_image = collections.defaultdict(list)
        for ann in coco_predictions:
            pred_by_image[int(ann["image_id"])].append(ann)

        for image_id in image_ids:
            image_id = int(image_id)
            if image_id not in self.images_by_id:
                continue
            image_info = self.images_by_id[image_id]
            height = int(image_info["height"])
            width = int(image_info["width"])

            gt_semantic = self._gt_semantic(image_id)
            pred_semantic = np.zeros((height, width), dtype=np.int32)
            pred_score_map = np.zeros((height, width), dtype=np.float32)

            for ann in pred_by_image.get(image_id, []):
                cat_id = int(ann["category_id"])
                if cat_id not in self.cat_id_to_index or "segmentation" not in ann:
                    continue
                mask = base.mask_utils.decode(ann["segmentation"])
                if mask.ndim == 3:
                    mask = mask[..., 0]
                mask = mask.astype(bool)
                if not np.any(mask):
                    continue
                score = float(ann.get("score", 0.0))
                overwrite = mask & (score >= pred_score_map)
                pred_semantic[overwrite] = self.cat_id_to_index[cat_id]
                pred_score_map[overwrite] = score

            self._add_confusion(gt_semantic, pred_semantic)

    def update_from_prob_maps(self, image_ids, semantic_prob_maps, threshold=0.5):
        for image_id in image_ids:
            image_id = int(image_id)
            if image_id not in self.images_by_id:
                continue
            image_info = self.images_by_id[image_id]
            height = int(image_info["height"])
            width = int(image_info["width"])

            gt_semantic = self._gt_semantic(image_id)
            pred_semantic = np.zeros((height, width), dtype=np.int32)
            pred_score_map = np.zeros((height, width), dtype=np.float32)

            for cat_id, prob_map in semantic_prob_maps.get(image_id, {}).items():
                cat_id = int(cat_id)
                if cat_id not in self.cat_id_to_index:
                    continue
                prob_map = np.asarray(prob_map, dtype=np.float32)
                if prob_map.shape != (height, width):
                    prob_tensor = torch.from_numpy(prob_map).float().unsqueeze(0).unsqueeze(0)
                    prob_map = (
                        torch.nn.functional.interpolate(
                            prob_tensor,
                            size=(height, width),
                            mode="bilinear",
                            align_corners=False,
                        )
                        .squeeze()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )

                overwrite = prob_map >= pred_score_map
                pred_semantic[overwrite] = self.cat_id_to_index[cat_id]
                pred_score_map[overwrite] = prob_map[overwrite]

            pred_semantic[pred_score_map < float(threshold)] = 0
            self._add_confusion(gt_semantic, pred_semantic)

    def metrics(self, prefix="semantic"):
        tp = np.diag(self.confusion).astype(np.float64)
        gt_pixels = self.confusion.sum(axis=1).astype(np.float64)
        pred_pixels = self.confusion.sum(axis=0).astype(np.float64)

        fg_tp = tp[1:]
        fg_gt = gt_pixels[1:]
        fg_pred = pred_pixels[1:]

        class_union = fg_gt + fg_pred - fg_tp
        class_iou = np.divide(
            fg_tp,
            class_union,
            out=np.zeros_like(fg_tp),
            where=class_union > 0,
        )
        class_f1 = np.divide(
            2.0 * fg_tp,
            fg_gt + fg_pred,
            out=np.zeros_like(fg_tp),
            where=(fg_gt + fg_pred) > 0,
        )

        valid_iou = class_union > 0
        valid_f1 = (fg_gt + fg_pred) > 0

        total_fg_tp = float(fg_tp.sum())
        total_fg_fp = float((fg_pred - fg_tp).sum())
        total_fg_fn = float((fg_gt - fg_tp).sum())
        micro_f1 = (
            (2.0 * total_fg_tp) / (2.0 * total_fg_tp + total_fg_fp + total_fg_fn + 1e-6)
        )
        total_pixels = float(self.confusion.sum())
        pixel_accuracy = float(tp.sum()) / (total_pixels + 1e-6)

        return {
            f"{prefix}_mIoU": float(class_iou[valid_iou].mean()) if np.any(valid_iou) else 0.0,
            f"{prefix}_macro_F1": float(class_f1[valid_f1].mean()) if np.any(valid_f1) else 0.0,
            f"{prefix}_micro_F1": float(micro_f1),
            f"{prefix}_pixel_accuracy": float(pixel_accuracy),
            f"{prefix}_num_classes": len(self.sorted_cat_ids),
        }


def assign_prediction_ids(predictions, start_id):
    for offset, pred in enumerate(predictions):
        pred["id"] = start_id + offset
    return start_id + len(predictions)


def build_model(config, config_path, weights_path, use_base_model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_cfg = {} if config is None else config.get("model", {})
    srf_cfg = model_cfg.get("srf_lite", {})

    print("\nBuilding SAM3 model...")
    model = base.build_sam3_image_model(
        device=device.type,
        compile=False,
        load_from_HF=True,
        bpe_path="sam3/assets/bpe_simple_vocab_16e6.txt.gz",
        eval_mode=False,
        use_srf_lite=bool(srf_cfg.get("enabled", False)),
        srf_num_levels=int(srf_cfg.get("num_levels", 4)),
        srf_bottleneck_dim=srf_cfg.get("bottleneck_dim", None),
        srf_interpolation_mode=str(srf_cfg.get("interpolation_mode", "bilinear")),
        srf_alpha_init=float(srf_cfg.get("alpha_init", 0.0)),
    )

    if use_base_model:
        stats = base.count_parameters(model)
        print(f"Total params: {stats['total_parameters']:,}")
    else:
        if config_path is None or weights_path is None:
            raise ValueError("config_path and weights_path are required without --use-base-model")

        print("Applying LoRA configuration...")
        lora_cfg = config["lora"]
        lora_config = base.LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        model = base.apply_lora_to_model(model, lora_config)

        print(f"\nLoading LoRA weights from {weights_path}...")
        base.load_lora_weights(model, weights_path)

        stats = base.count_parameters(model)
        print(
            f"Trainable params: {stats['trainable_parameters']:,} "
            f"({stats['trainable_percentage']:.2f}%)"
        )

    model.to(device)
    model.eval()
    return model, device


def stream_validate(
    config,
    config_path,
    weights_path,
    val_data_dir,
    num_samples=None,
    prob_threshold=0.3,
    nms_iou=0.7,
    merge_cracks=False,
    merge_iou=0.15,
    use_base_model=False,
    batch_size_override=None,
    num_workers=None,
    pin_memory=None,
    max_detections_per_query=100,
    query_mode="all_categories",
    category_chunk_size=None,
):
    batch_size = 1 if use_base_model else int(config["training"]["batch_size"])
    if batch_size_override is not None:
        batch_size = int(batch_size_override)

    model, device = build_model(config, config_path, weights_path, use_base_model)

    print(f"\nLoading validation data from {val_data_dir}...")
    val_ds = DirectCOCODataset(
        val_data_dir,
        query_mode=query_mode,
        category_chunk_size=category_chunk_size,
    )

    if num_samples:
        print(f"\n[INFO] Limiting validation to {num_samples} samples for debugging")

    print("\n[INFO] Creating 288-resolution GT once for streaming semantic metrics...")
    coco_gt_288_all = base.create_coco_gt_from_dataset(
        val_ds,
        image_ids=None,
        mask_resolution=288,
    )
    semantic_acc = SemanticConfusionAccumulator(coco_gt_288_all)
    semantic_head_acc = SemanticConfusionAccumulator(coco_gt_288_all)

    def collate_fn(batch):
        return base.collate_fn_api(batch, dict_key="input", with_seg_masks=True)

    loader_num_workers = 4 if num_workers is None else int(num_workers)
    loader_pin_memory = True if pin_memory is None else bool(pin_memory)
    val_loader = base.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=loader_num_workers,
        pin_memory=loader_pin_memory,
    )

    metrics_result = {
        "use_base_model": bool(use_base_model),
        "config_path": config_path,
        "weights_path": weights_path,
        "val_data_dir": val_data_dir,
        "num_samples": num_samples,
        "query_mode": query_mode,
        "category_chunk_size": (
            int(category_chunk_size) if category_chunk_size is not None else None
        ),
        "prob_threshold": float(prob_threshold),
        "nms_iou": float(nms_iou),
        "merge_cracks": bool(merge_cracks),
        "merge_iou": float(merge_iou),
    }

    all_image_ids = []
    all_category_ids = []
    pred_id_288 = 0
    pred_id_bbox = 0

    temp_dir = tempfile.mkdtemp(prefix="sam3_coco_stream_")
    pred_file = os.path.join(temp_dir, "pred.json")
    pred_bbox_file = os.path.join(temp_dir, "pred_bbox_original_res.json")

    print("\n" + "=" * 80)
    print("RUNNING STREAMING VALIDATION")
    print("=" * 80)
    print(f"[INFO] Streaming temp dir: {temp_dir}")

    use_amp = device.type == "cuda"
    with JsonArrayWriter(pred_file) as pred_writer, JsonArrayWriter(pred_bbox_file) as pred_bbox_writer:
        with torch.no_grad():
            for batch_idx, batch_dict in enumerate(tqdm(val_loader, desc="Validation")):
                if num_samples and batch_idx * batch_size >= num_samples:
                    break

                input_batch = base.move_to_device(batch_dict["input"], device)

                if use_amp:
                    with torch.amp.autocast("cuda"):
                        outputs_list = model(input_batch)
                else:
                    outputs_list = model(input_batch)

                with base.SAM3Output.iteration_mode(
                    outputs_list, iter_mode=base.SAM3Output.IterMode.ALL_STEPS_PER_STAGE
                ) as outputs_iter:
                    final_stage = list(outputs_iter)[-1]
                    final_outputs = final_stage[-1]

                    batch_size_actual = final_outputs["pred_logits"].shape[0]
                    query_coco_image_ids = None
                    query_category_ids = None
                    if hasattr(input_batch, "find_metadatas") and len(input_batch.find_metadatas) > 0:
                        stage_meta = input_batch.find_metadatas[0]
                        if hasattr(stage_meta, "coco_image_id"):
                            meta_ids = stage_meta.coco_image_id
                            query_coco_image_ids = (
                                meta_ids.detach().cpu().view(-1).tolist()
                                if isinstance(meta_ids, torch.Tensor)
                                else list(meta_ids)
                            )
                        if hasattr(stage_meta, "original_category_id"):
                            meta_cats = stage_meta.original_category_id
                            query_category_ids = (
                                meta_cats.detach().cpu().view(-1).tolist()
                                if isinstance(meta_cats, torch.Tensor)
                                else list(meta_cats)
                            )

                    batch_predictions = []
                    batch_image_ids = []
                    batch_category_ids = []
                    batch_semantic_prob_maps = collections.defaultdict(dict)

                    for i in range(batch_size_actual):
                        img_id = (
                            int(query_coco_image_ids[i])
                            if query_coco_image_ids is not None and i < len(query_coco_image_ids)
                            else batch_idx * batch_size + i
                        )
                        category_id = (
                            int(query_category_ids[i])
                            if query_category_ids is not None and i < len(query_category_ids)
                            else 1
                        )
                        all_image_ids.append(img_id)
                        all_category_ids.append(category_id)
                        batch_image_ids.append(img_id)
                        batch_category_ids.append(category_id)
                        batch_predictions.append(
                            {
                                "pred_logits": final_outputs["pred_logits"][i].detach().cpu(),
                                "pred_boxes": final_outputs["pred_boxes"][i].detach().cpu(),
                                "pred_masks": final_outputs["pred_masks"][i].detach().cpu(),
                            }
                        )

                        if "semantic_seg" in final_outputs:
                            semantic_prob = (
                                torch.sigmoid(final_outputs["semantic_seg"][i])
                                .squeeze()
                                .detach()
                                .float()
                                .cpu()
                                .numpy()
                            )
                            cached_prob = batch_semantic_prob_maps[img_id].get(category_id)
                            if cached_prob is None:
                                batch_semantic_prob_maps[img_id][category_id] = semantic_prob
                            else:
                                batch_semantic_prob_maps[img_id][category_id] = np.maximum(
                                    cached_prob, semantic_prob
                                )

                    batch_coco_predictions = base.convert_predictions_to_coco_format(
                        batch_predictions,
                        batch_image_ids,
                        category_ids=batch_category_ids,
                        resolution=288,
                        prob_threshold=prob_threshold,
                        nms_iou_threshold=nms_iou,
                        max_detections=max_detections_per_query,
                        merge_cracks=merge_cracks,
                        merge_iou_threshold=merge_iou,
                        verbose=False,
                    )
                    batch_coco_predictions_bbox = base.convert_predictions_to_coco_format_original_res(
                        batch_predictions,
                        batch_image_ids,
                        dataset=val_ds,
                        category_ids=batch_category_ids,
                        model_resolution=288,
                        prob_threshold=prob_threshold,
                        nms_iou_threshold=nms_iou,
                        max_detections=max_detections_per_query,
                        merge_cracks=merge_cracks,
                        merge_iou_threshold=merge_iou,
                        debug=False,
                    )

                    pred_id_288 = assign_prediction_ids(batch_coco_predictions, pred_id_288)
                    pred_id_bbox = assign_prediction_ids(batch_coco_predictions_bbox, pred_id_bbox)
                    pred_writer.write_many(batch_coco_predictions)
                    pred_bbox_writer.write_many(batch_coco_predictions_bbox)

                    batch_unique_image_ids = list(dict.fromkeys(int(x) for x in batch_image_ids))
                    semantic_acc.update_from_predictions(
                        batch_unique_image_ids,
                        batch_coco_predictions,
                    )
                    semantic_head_acc.update_from_prob_maps(
                        batch_unique_image_ids,
                        batch_semantic_prob_maps,
                        threshold=0.5,
                    )

                    del batch_predictions, batch_image_ids, batch_category_ids
                    del batch_coco_predictions, batch_coco_predictions_bbox
                    del batch_semantic_prob_maps
                    del final_outputs, final_stage, outputs_list

                if device.type == "cuda" and (batch_idx + 1) % 50 == 0:
                    torch.cuda.empty_cache()

    unique_image_ids = list(dict.fromkeys(int(x) for x in all_image_ids))
    unique_category_ids = sorted(set(int(x) for x in all_category_ids))
    print(
        f"\nCollected predictions for {len(all_image_ids)} query-items "
        f"across {len(unique_image_ids)} unique images and {len(unique_category_ids)} categories"
    )
    print(f"[INFO] Total predictions after SAM3 NMS filtering (288 eval): {pred_id_288}")
    print(f"[INFO] Total predictions after SAM3 NMS filtering (original-res bbox eval): {pred_id_bbox}")

    metrics_result["num_query_items"] = len(all_image_ids)
    metrics_result["num_unique_images"] = len(unique_image_ids)
    metrics_result["num_unique_categories"] = len(unique_category_ids)
    metrics_result["num_predictions"] = int(pred_id_bbox)
    metrics_result["num_predictions_288"] = int(pred_id_288)
    metrics_result["num_predictions_original_res"] = int(pred_id_bbox)

    print("\n" + "=" * 80)
    print("COMPUTING METRICS")
    print("=" * 80)

    if len(unique_image_ids) == len(val_ds):
        coco_gt_dict = coco_gt_288_all
    else:
        coco_gt_dict = base.create_coco_gt_from_dataset(
            val_ds,
            image_ids=unique_image_ids,
            mask_resolution=288,
        )

    gt_annotations = coco_gt_dict.get("annotations", [])
    gt_annotations_with_seg = sum(1 for ann in gt_annotations if "segmentation" in ann)
    has_full_gt_segmentation = (
        len(gt_annotations) > 0 and gt_annotations_with_seg == len(gt_annotations)
    )
    metrics_result["has_gt_segmentation"] = bool(has_full_gt_segmentation)

    if pred_id_288 <= 0:
        print("\n[ERROR] No predictions generated! Cannot compute metrics.")
        return metrics_result

    gt_file = os.path.join(temp_dir, "gt.json")
    gt_bbox_file = os.path.join(temp_dir, "gt_bbox_original_res.json")
    coco_gt_bbox_dict = base.create_coco_gt_from_dataset_original_res(
        val_ds,
        image_ids=unique_image_ids,
        debug=False,
    )

    with open(gt_file, "w", encoding="utf-8") as f:
        json.dump(coco_gt_dict, f)
    with open(gt_bbox_file, "w", encoding="utf-8") as f:
        json.dump(coco_gt_bbox_dict, f)

    print("\n" + "=" * 80)
    print("COCO mAP EVALUATION")
    print("=" * 80)

    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull):
            coco_gt = base.COCO(str(gt_file))
            coco_dt = coco_gt.loadRes(str(pred_file))
            coco_gt_bbox = base.COCO(str(gt_bbox_file))
            coco_dt_bbox = (
                coco_gt_bbox.loadRes(str(pred_bbox_file))
                if pred_id_bbox > 0
                else None
            )

    print("\nBBox AP (bbox, 288 resolution):")
    coco_eval_bbox = base.run_coco_eval(coco_gt, coco_dt, "bbox")
    map_bbox_288 = coco_eval_bbox.stats[0]
    map50_bbox_288 = coco_eval_bbox.stats[1]
    map75_bbox_288 = coco_eval_bbox.stats[2]
    metrics_result["APbbox_288"] = float(map_bbox_288)
    metrics_result["APbbox50_288"] = float(map50_bbox_288)
    metrics_result["APbbox75_288"] = float(map75_bbox_288)

    map_bbox = map_bbox_288
    map50_bbox = map50_bbox_288
    map75_bbox = map75_bbox_288
    has_original_bbox_eval = False
    if coco_dt_bbox is not None:
        print("\nBBox AP (bbox, original resolution):")
        coco_eval_bbox_original = base.run_coco_eval(coco_gt_bbox, coco_dt_bbox, "bbox")
        map_bbox = coco_eval_bbox_original.stats[0]
        map50_bbox = coco_eval_bbox_original.stats[1]
        map75_bbox = coco_eval_bbox_original.stats[2]
        has_original_bbox_eval = True
        metrics_result["APbbox_original_res"] = float(map_bbox)
        metrics_result["APbbox50_original_res"] = float(map50_bbox)
        metrics_result["APbbox75_original_res"] = float(map75_bbox)

    metrics_result["APbbox"] = float(map_bbox)
    metrics_result["APbbox50"] = float(map50_bbox)
    metrics_result["APbbox75"] = float(map75_bbox)

    if has_full_gt_segmentation:
        print("\nMask AP (segm):")
        coco_eval_segm = base.run_coco_eval(coco_gt, coco_dt, "segm")
        map_segm = coco_eval_segm.stats[0]
        map50_segm = coco_eval_segm.stats[1]
        map75_segm = coco_eval_segm.stats[2]
        metrics_result["mAP"] = float(map_segm)
        metrics_result["mAP50"] = float(map50_segm)
        metrics_result["mAP75"] = float(map75_segm)
        metrics_result["APmask"] = float(map_segm)
        metrics_result["APmask50"] = float(map50_segm)
        metrics_result["APmask75"] = float(map75_segm)

        print("\n" + "=" * 80)
        print("cgF1 EVALUATION")
        print("=" * 80)
        cgf1_evaluator = base.CGF1Evaluator(
            gt_path=str(gt_file),
            iou_type="segm",
            verbose=True,
            use_cats=True,
        )
        cgf1_results = cgf1_evaluator.evaluate(str(pred_file))
        cgf1 = cgf1_results.get("cgF1_eval_segm_cgF1", 0.0)
        cgf1_50 = cgf1_results.get("cgF1_eval_segm_cgF1@0.5", 0.0)
        cgf1_75 = cgf1_results.get("cgF1_eval_segm_cgF1@0.75", 0.0)
        metrics_result["cgF1"] = float(cgf1)
        metrics_result["cgF1_50"] = float(cgf1_50)
        metrics_result["cgF1_75"] = float(cgf1_75)

        print("\n" + "=" * 80)
        print("SEMANTIC mIoU / F1 EVALUATION")
        print("=" * 80)
        semantic_metrics = semantic_acc.metrics(prefix="semantic")
        semantic_head_metrics = semantic_head_acc.metrics(prefix="semantic_head")
        metrics_result.update({k: float(v) if isinstance(v, float) else v for k, v in semantic_metrics.items()})
        metrics_result.update({k: float(v) if isinstance(v, float) else v for k, v in semantic_head_metrics.items()})

        semantic_miou = semantic_metrics["semantic_mIoU"]
        semantic_macro_f1 = semantic_metrics["semantic_macro_F1"]
        semantic_micro_f1 = semantic_metrics["semantic_micro_F1"]
        semantic_pixel_acc = semantic_metrics["semantic_pixel_accuracy"]
        semantic_head_miou = semantic_head_metrics["semantic_head_mIoU"]
        semantic_head_macro_f1 = semantic_head_metrics["semantic_head_macro_F1"]
        semantic_head_micro_f1 = semantic_head_metrics["semantic_head_micro_F1"]
        semantic_head_pixel_acc = semantic_head_metrics["semantic_head_pixel_accuracy"]

        print(f"Semantic classes evaluated: {semantic_metrics['semantic_num_classes']}")
        print(f"Multi-class semantic mIoU: {semantic_miou:.4f}")
        print(f"Multi-class pixel F1 (macro): {semantic_macro_f1:.4f}")
        print(f"Multi-class pixel F1 (micro): {semantic_micro_f1:.4f}")
        print(f"Pixel accuracy: {semantic_pixel_acc:.4f}")
        print("\nDirect semantic head metrics:")
        print(f"Semantic-head mIoU: {semantic_head_miou:.4f}")
        print(f"Semantic-head pixel F1 (macro): {semantic_head_macro_f1:.4f}")
        print(f"Semantic-head pixel F1 (micro): {semantic_head_micro_f1:.4f}")
        print(f"Semantic-head pixel accuracy: {semantic_head_pixel_acc:.4f}")
    else:
        print(
            "\n[WARN] Ground truth annotations do not all contain segmentation masks "
            f"({gt_annotations_with_seg}/{len(gt_annotations)} with segmentation). "
            "Skipping APmask, cgF1, and semantic metrics."
        )

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    if has_original_bbox_eval:
        print(f"APbbox (IoU 0.50:0.95, original res): {map_bbox:.4f}")
        print(f"APbbox@50 (original res): {map50_bbox:.4f}")
        print(f"APbbox@75 (original res): {map75_bbox:.4f}")
    else:
        print("APbbox original-res: skipped (no original-res bbox predictions)")
    print(f"APbbox (IoU 0.50:0.95, 288 eval): {map_bbox_288:.4f}")
    print(f"APbbox@50 (288 eval): {map50_bbox_288:.4f}")
    print(f"APbbox@75 (288 eval): {map75_bbox_288:.4f}")
    if has_full_gt_segmentation:
        print(f"APmask (IoU 0.50:0.95): {map_segm:.4f}")
        print(f"APmask@50: {map50_segm:.4f}")
        print(f"APmask@75: {map75_segm:.4f}")
        print(f"cgF1 (IoU 0.50:0.95): {cgf1:.4f}")
        print(f"cgF1@50: {cgf1_50:.4f}")
        print(f"cgF1@75: {cgf1_75:.4f}")
        print(f"Semantic mIoU: {semantic_miou:.4f}")
        print(f"Semantic pixel F1 (macro): {semantic_macro_f1:.4f}")
        print(f"Semantic pixel F1 (micro): {semantic_micro_f1:.4f}")
        print(f"Pixel accuracy: {semantic_pixel_acc:.4f}")
        print(f"Semantic-head mIoU: {semantic_head_miou:.4f}")
        print(f"Semantic-head pixel F1 (macro): {semantic_head_macro_f1:.4f}")
        print(f"Semantic-head pixel F1 (micro): {semantic_head_micro_f1:.4f}")
        print(f"Semantic-head pixel accuracy: {semantic_head_pixel_acc:.4f}")
    else:
        print("APmask / cgF1 / semantic metrics: skipped (bbox-only or mixed GT without full segmentation)")
    print("=" * 80)

    try:
        import shutil

        shutil.rmtree(temp_dir)
    except Exception:
        pass

    return metrics_result


def main():
    parser = argparse.ArgumentParser(
        description="Validate SAM3 LoRA on COCO2017 using the full validation split"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/coco2017_lora_config.yaml",
        help="Path to COCO training config",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to LoRA weights. Defaults to output.output_dir/best_lora_weights.pt",
    )
    parser.add_argument(
        "--val_data_dir",
        type=str,
        default=None,
        help="Validation split directory. Defaults to training.data_dir/valid",
    )
    parser.add_argument(
        "--use-base-model",
        action="store_true",
        help="Validate the base SAM3 model without LoRA weights",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional debug limit. Leave unset for full COCO validation.",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.3,
        help="Probability threshold for filtering predictions",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.7,
        help="NMS IoU threshold",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Enable aggressive merging of overlapping segments",
    )
    parser.add_argument(
        "--merge-iou",
        type=float,
        default=0.15,
        help="IoU threshold for merging overlapping predictions",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Validation batch size override. Defaults to the config value.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Validation DataLoader workers. Defaults to validate_sam3_lora.py behavior.",
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable DataLoader pin_memory. By default this follows validate_sam3_lora.py.",
    )
    parser.add_argument(
        "--disable-semantic-head-cache",
        action="store_true",
        help="Legacy cache-validation only: disable dense semantic-head probability-map caching.",
    )
    parser.add_argument(
        "--max-detections-per-query",
        type=int,
        default=100,
        help="Cap predictions kept per image/category query before COCO eval.",
    )
    parser.add_argument(
        "--query-mode",
        type=str,
        choices=["all_categories", "gt_categories"],
        default="all_categories",
        help=(
            "Category query protocol. all_categories runs closed-set/category mAP "
            "by querying every category on every image; gt_categories is the legacy "
            "GT-present-category prompted evaluation."
        ),
    )
    parser.add_argument(
        "--category-chunk-size",
        type=int,
        default=None,
        help=(
            "Number of categories queried per image datapoint in all_categories mode. "
            "Use this to reduce memory; omit or pass 0 to query all categories at once."
        ),
    )
    parser.add_argument(
        "--legacy-cache-validation",
        action="store_true",
        help="Use the original cache-heavy validate_sam3_lora.py path.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    val_data_dir = args.val_data_dir or default_val_data_dir(config)

    if args.use_base_model:
        config_path = None
        weights_path = None
    else:
        config_path = args.config
        weights_path = args.weights or default_weights_path(config)

    print(
        "[COCO validation] settings: "
        f"batch_size={args.batch_size}, num_workers={args.num_workers}, "
        f"pin_memory={'disabled' if args.no_pin_memory else 'base-default'}, "
        f"query_mode={args.query_mode}, "
        f"category_chunk_size={args.category_chunk_size}, "
        f"max_detections_per_query={args.max_detections_per_query}, "
        f"streaming={not args.legacy_cache_validation}"
    )

    if not args.legacy_cache_validation:
        stream_validate(
            config=config,
            config_path=config_path,
            weights_path=weights_path,
            val_data_dir=val_data_dir,
            num_samples=args.num_samples,
            prob_threshold=args.prob_threshold,
            nms_iou=args.nms_iou,
            merge_cracks=args.merge,
            merge_iou=args.merge_iou,
            use_base_model=args.use_base_model,
            batch_size_override=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=False if args.no_pin_memory else None,
            max_detections_per_query=args.max_detections_per_query,
            query_mode=args.query_mode,
            category_chunk_size=args.category_chunk_size,
        )
    else:
        with validation_config_path(config_path, config, args.batch_size) as effective_config_path:
            with LowMemoryValidationPatch(
                num_workers=args.num_workers,
                pin_memory=False if args.no_pin_memory else None,
                keep_semantic_head_cache=not args.disable_semantic_head_cache,
                max_detections_per_query=args.max_detections_per_query,
            ):
                base.validate(
                    config_path=effective_config_path,
                    weights_path=weights_path,
                    val_data_dir=val_data_dir,
                    num_samples=args.num_samples,
                    prob_threshold=args.prob_threshold,
                    nms_iou=args.nms_iou,
                    merge_cracks=args.merge,
                    merge_iou=args.merge_iou,
                    use_base_model=args.use_base_model,
                    query_mode=args.query_mode,
                    category_chunk_size=args.category_chunk_size,
                )


if __name__ == "__main__":
    main()
