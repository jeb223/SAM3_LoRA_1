#!/usr/bin/env python3
"""
COCO2017-specific SAM3 LoRA training entrypoint.

This is a thin wrapper around train_sam3_lora_native.SAM3TrainerNative, so
model construction, LoRA injection, SRF-lite, boundary/topology loss, semantic
loss, closed-set prompts, resume logic, AMP, and DDP behavior stay in the
native trainer. This file only applies COCO-specific dataset behavior:
  - uncompressed COCO RLE masks are decoded correctly
  - training split can be limited with training.train_images_per_epoch
  - validation split is not limited
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

import train_sam3_lora_native as native


_ORIGINAL_MASK_DECODE = native.mask_utils.decode
_ORIGINAL_FR_PY_OBJECTS = native.mask_utils.frPyObjects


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


def install_coco_mask_decode_patch():
    native.mask_utils.decode = decode_coco_mask


def print_native_trainer_context(config_path):
    native.print_rank0(
        "COCO entrypoint uses latest native trainer: "
        f"{Path(native.__file__).resolve()}"
    )
    native.print_rank0(f"Training config: {Path(config_path).resolve()}")


class LimitedRandomSampler(Sampler):
    """Sample a fixed number of training images; reshuffles every DataLoader pass."""

    def __init__(self, data_source, num_samples, seed=42, shuffle=True):
        self.data_source = data_source
        self.num_samples = min(int(num_samples), len(data_source))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.data_source), generator=generator).tolist()
        else:
            indices = list(range(len(self.data_source)))

        self.epoch += 1
        return iter(indices[: self.num_samples])

    def __len__(self):
        return self.num_samples


class LimitedDistributedSampler(Sampler):
    """Distributed sampler that limits the global training images per epoch."""

    def __init__(
        self,
        data_source,
        num_samples_per_epoch,
        num_replicas=None,
        rank=None,
        seed=42,
        shuffle=True,
    ):
        if num_replicas is None:
            num_replicas = native.get_world_size()
        if rank is None:
            rank = native.get_rank()

        self.data_source = data_source
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self.global_num_samples = min(int(num_samples_per_epoch), len(data_source))
        self.num_samples = int(np.ceil(self.global_num_samples / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.data_source), generator=generator).tolist()
        else:
            indices = list(range(len(self.data_source)))

        indices = indices[: self.global_num_samples]
        while len(indices) < self.total_size:
            indices += indices[: self.total_size - len(indices)]

        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


class CocoSamplerPatch:
    """Temporarily patch the native module to limit train DataLoader sampling."""

    def __init__(self, train_images_per_epoch, seed):
        self.train_images_per_epoch = int(train_images_per_epoch or 0)
        self.seed = int(seed)
        self.original_dataloader = native.DataLoader
        self.original_distributed_sampler = native.DistributedSampler
        self.reported = False

    @staticmethod
    def is_train_split(dataset):
        return getattr(dataset, "split", None) == "train"

    def should_limit(self, dataset):
        return (
            self.train_images_per_epoch > 0
            and self.is_train_split(dataset)
            and self.train_images_per_epoch < len(dataset)
        )

    def dataloader(self, dataset, *args, **kwargs):
        if self.should_limit(dataset) and kwargs.get("sampler") is None:
            kwargs["sampler"] = LimitedRandomSampler(
                dataset,
                num_samples=self.train_images_per_epoch,
                seed=self.seed,
                shuffle=True,
            )
            kwargs["shuffle"] = False
            self.report_once(dataset)
        return self.original_dataloader(dataset, *args, **kwargs)

    def distributed_sampler(self, dataset, *args, **kwargs):
        if self.should_limit(dataset):
            self.report_once(dataset)
            return LimitedDistributedSampler(
                dataset,
                num_samples_per_epoch=self.train_images_per_epoch,
                num_replicas=kwargs.get("num_replicas"),
                rank=kwargs.get("rank"),
                seed=self.seed,
                shuffle=kwargs.get("shuffle", True),
            )
        return self.original_distributed_sampler(dataset, *args, **kwargs)

    def report_once(self, dataset):
        if not self.reported:
            native.print_rank0(
                f"COCO training images per epoch: "
                f"{self.train_images_per_epoch:,}/{len(dataset):,}"
            )
            self.reported = True

    def __enter__(self):
        native.DataLoader = self.dataloader
        native.DistributedSampler = self.distributed_sampler
        return self

    def __exit__(self, exc_type, exc, tb):
        native.DataLoader = self.original_dataloader
        native.DistributedSampler = self.original_distributed_sampler
        return False


class SAM3TrainerCoco(native.SAM3TrainerNative):
    def train(self):
        train_cfg = self.config.get("training", {})
        train_images_per_epoch = train_cfg.get("train_images_per_epoch", 10000)
        seed = train_cfg.get("seed", 42)

        with CocoSamplerPatch(train_images_per_epoch, seed):
            return super().train()


def launch_distributed_training(args):
    import subprocess

    devices = args.device
    num_gpus = len(devices)
    device_str = ",".join(map(str, devices))

    print(f"Launching COCO training on GPUs: {devices}")
    print(f"Number of processes: {num_gpus}")

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        "--master_port",
        str(args.master_port),
        sys.argv[0],
        "--config",
        args.config,
        "--device",
        *map(str, devices),
        "--_launched_by_torchrun",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device_str

    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Train SAM3 LoRA on COCO2017")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/coco2017_lora_config.yaml",
        help="Path to COCO training YAML config",
    )
    parser.add_argument(
        "--device",
        type=int,
        nargs="+",
        default=[0],
        help="GPU device ID(s) to use",
    )
    parser.add_argument(
        "--master_port",
        type=int,
        default=29500,
        help="Master port for distributed training",
    )
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--_launched_by_torchrun", action="store_true")
    args = parser.parse_args()

    num_devices = len(args.device)
    is_torchrun_subprocess = args._launched_by_torchrun or "LOCAL_RANK" in os.environ

    if num_devices > 1 and not is_torchrun_subprocess:
        launch_distributed_training(args)
        return

    multi_gpu = num_devices > 1 and is_torchrun_subprocess

    if not multi_gpu and num_devices == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[0])
        print(f"Using single GPU: {args.device[0]}")

    install_coco_mask_decode_patch()
    print_native_trainer_context(args.config)

    trainer = SAM3TrainerCoco(args.config, multi_gpu=multi_gpu)
    trainer.train()


if __name__ == "__main__":
    main()
