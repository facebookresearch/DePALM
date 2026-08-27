# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset registry with optional audio/video dependencies."""

from .data_base import load_dataset_from_config
from .vqa import AOkVqaDataset, OkVqaDataset, VQADataset


DATASETS = {
    "VQA": VQADataset,
    "OKVQA": OkVqaDataset,
    "AOKVQA": AOkVqaDataset,
}

try:
    from .vis_datasets import CocoKarpathyDataset, TextcapsDataset, TextVQADataset

    DATASETS.update({
        "COCO_karpathy": CocoKarpathyDataset,
        "textcaps": TextcapsDataset,
        "text_vqa": TextVQADataset,
    })
except ImportError:
    pass

try:
    from .audiocaps import AudioCapsDataset

    DATASETS["audiocaps"] = AudioCapsDataset
except ImportError:
    pass

try:
    from .video import MSRVTTCaptionDataset

    DATASETS["msrvtt"] = MSRVTTCaptionDataset
except ImportError:
    pass
