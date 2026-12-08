"""
coco_ids.py

COCO class identifiers: the 91-id category ids (used in configs/dataset/categories.yaml)
versus the 80 contiguous indices used by YOLO / Ultralytics models, plus the YOLO class
list of our fine-tuned detector (COCO-80 followed by the ego classes, spec §11).

These are definitions of the COCO 2017 dataset, not tunable values.

Inputs : COCO category ids / YOLO indices
Outputs: the other identifier, class name lists
Used by: run_tracker.py, swap_detector.py, yolo_finetune/build_dataset.py
"""
from __future__ import annotations

# COCO 2017 category ids that have no images (ids run 1..90 with these gaps).
COCO_MISSING_IDS = (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
COCO_MAX_ID = 90

COCO80_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

_VALID_IDS = [i for i in range(1, COCO_MAX_ID + 1) if i not in COCO_MISSING_IDS]


def coco_id_to_yolo_index(coco_id: int) -> int:
    """
    Contiguous YOLO index (0..79) of a COCO category id (1..90).

    Example:
        >>> coco_id_to_yolo_index(8)   # truck
        7
    """
    return _VALID_IDS.index(coco_id)


def yolo_index_to_coco_id(index: int) -> int:
    """COCO category id of a contiguous YOLO index (0..79); raises IndexError beyond."""
    return _VALID_IDS[index]


def yolo_class_names(ego_classes: list[str]) -> list[str]:
    """Class list of the fine-tuned detector: COCO-80 then the ego classes (indices 80, 81)."""
    return list(COCO80_NAMES) + list(ego_classes)


def ego_yolo_indices(ego_classes: list[str]) -> list[int]:
    """YOLO indices of the ego classes in the fine-tuned detector."""
    return [len(COCO80_NAMES) + i for i in range(len(ego_classes))]
