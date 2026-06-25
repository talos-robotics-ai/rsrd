"""
Utilities for exporting RSRD demo tracking outputs for downstream filtering.

This module is intentionally read-only with respect to tracking state: it only
serializes data already produced by the tracker.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np


def to_numpy_safe(x: Any) -> Any:
    """Convert tensors/arrays to CPU NumPy values while preserving containers."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        # Torch tensors may live on CUDA; detach and move to CPU before saving.
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: to_numpy_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        converted = [to_numpy_safe(v) for v in x]
        return type(x)(converted)
    return x


def serialize_hands_info(hands_info: dict[int, tuple[Any, Any]]) -> dict[int, dict[str, Any]]:
    """Serialize optimizer.hands_info while keeping all available HaMeR fields."""
    serialized: dict[int, dict[str, Any]] = {}
    for frame_id, hands in sorted(hands_info.items()):
        left_hand, right_hand = hands
        serialized[int(frame_id)] = {
            "left": _serialize_hand(left_hand, handedness="left"),
            "right": _serialize_hand(right_hand, handedness="right"),
        }
    return serialized


def export_hands_summary(
    hands_info: dict[int, tuple[Any, Any]],
    frame_ids: np.ndarray,
    out_path: Path,
) -> tuple[int, int]:
    """Export fixed-shape hand arrays, padding missing detections with NaNs."""
    num_frames = len(frame_ids)
    left_valid = np.zeros(num_frames, dtype=bool)
    right_valid = np.zeros(num_frames, dtype=bool)
    left_keypoints = np.full((num_frames, 21, 3), np.nan, dtype=np.float32)
    right_keypoints = np.full((num_frames, 21, 3), np.nan, dtype=np.float32)

    include_left_verts = _any_hand_field(hands_info, hand_index=0, field="verts")
    include_right_verts = _any_hand_field(hands_info, hand_index=1, field="verts")
    left_verts = (
        np.full((num_frames, 778, 3), np.nan, dtype=np.float32)
        if include_left_verts
        else None
    )
    right_verts = (
        np.full((num_frames, 778, 3), np.nan, dtype=np.float32)
        if include_right_verts
        else None
    )

    frame_to_row = {int(frame_id): row for row, frame_id in enumerate(frame_ids)}
    for frame_id, (left_hand, right_hand) in hands_info.items():
        if int(frame_id) not in frame_to_row:
            continue
        row = frame_to_row[int(frame_id)]
        left_valid[row] = _fill_hand_summary(left_hand, left_keypoints[row], left_verts[row] if left_verts is not None else None)
        right_valid[row] = _fill_hand_summary(right_hand, right_keypoints[row], right_verts[row] if right_verts is not None else None)

    arrays: dict[str, np.ndarray] = {
        "frame_ids": frame_ids,
        "left_valid": left_valid,
        "right_valid": right_valid,
        "left_keypoints_3d": left_keypoints,
        "right_keypoints_3d": right_keypoints,
    }
    if left_verts is not None:
        arrays["left_verts"] = left_verts
    if right_verts is not None:
        arrays["right_verts"] = right_verts
    np.savez_compressed(out_path, **arrays)
    return int(left_valid.sum()), int(right_valid.sum())


def export_demo_info(
    optimizer: Any,
    out_dir: Path,
    extra_metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Export object trajectory, hand detections, camera info, and metadata."""
    extra_metadata = extra_metadata or {}
    out_dir.mkdir(parents=True, exist_ok=True)

    num_frames = int(getattr(optimizer, "part_deltas").shape[0])
    frame_ids = np.arange(num_frames, dtype=np.int64)
    fps = extra_metadata.get("video_fps")
    timestamps = frame_ids.astype(np.float64) / float(fps) if fps else None

    trajectory_path = out_dir / "object_trajectory.npz"
    _export_object_trajectory(optimizer, frame_ids, timestamps, trajectory_path)

    serialized_hands = serialize_hands_info(getattr(optimizer, "hands_info", {}) or {})
    hands_path = out_dir / "hands_info.pkl"
    with hands_path.open("wb") as f:
        pickle.dump(serialized_hands, f)

    summary_path = out_dir / "hands_info_summary.npz"
    left_count, right_count = export_hands_summary(
        getattr(optimizer, "hands_info", {}) or {},
        frame_ids,
        summary_path,
    )

    camera_path = out_dir / "camera_info.json"
    camera_info = _camera_info_from_metadata(extra_metadata)
    camera_path.write_text(json.dumps(camera_info, indent=2))

    metadata_path = out_dir / "export_metadata.json"
    metadata = {
        "source_video": extra_metadata.get("source_video"),
        "track_dir": extra_metadata.get("track_dir"),
        "number_of_frames": num_frames,
        "hands_saved": bool(serialized_hands),
        "left_hand_valid_frames": left_count,
        "right_hand_valid_frames": right_count,
        "coordinate_frame_notes": _coordinate_frame_notes(),
        "export_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(f"[export-demo-info] Saved export files to {out_dir}")
    print(
        "[export-demo-info] Exported "
        f"{num_frames} frames; left hand valid={left_count}, right hand valid={right_count}"
    )
    return metadata


def _serialize_hand(hand: Any, handedness: str) -> Optional[dict[str, Any]]:
    if hand is None:
        # Missing fields are allowed because HaMeR may fail on individual frames.
        return None
    hand_dict = dict(to_numpy_safe(hand))
    hand_dict.setdefault("handedness", handedness)
    hand_dict.setdefault("is_right", handedness == "right")
    if "mano_hand_global_orient" in hand_dict:
        hand_dict.setdefault("mano_global_orient", hand_dict["mano_hand_global_orient"])
    if "mano_hand_betas" in hand_dict:
        hand_dict.setdefault("mano_betas", hand_dict["mano_hand_betas"])
    hand_dict.setdefault("confidence", None)
    return hand_dict


def _first_detection(arr: Any, expected_shape: tuple[int, int]) -> Optional[np.ndarray]:
    arr_np = to_numpy_safe(arr)
    if arr_np is None:
        return None
    arr_np = np.asarray(arr_np)
    if arr_np.ndim == 3 and arr_np.shape[1:] == expected_shape and arr_np.shape[0] > 0:
        return arr_np[0].astype(np.float32)
    if arr_np.shape == expected_shape:
        return arr_np.astype(np.float32)
    return None


def _fill_hand_summary(hand: Any, keypoint_out: np.ndarray, verts_out: Optional[np.ndarray]) -> bool:
    if hand is None:
        return False
    hand_np = to_numpy_safe(hand)
    keypoints = _first_detection(hand_np.get("keypoints_3d"), (21, 3))
    if keypoints is None:
        return False
    # Summary arrays use NaN padding so downstream filters can vectorize masks.
    keypoint_out[:] = keypoints
    if verts_out is not None:
        verts = _first_detection(hand_np.get("verts"), (778, 3))
        if verts is not None:
            verts_out[:] = verts
    return True


def _any_hand_field(hands_info: dict[int, tuple[Any, Any]], hand_index: int, field: str) -> bool:
    for hands in hands_info.values():
        hand = hands[hand_index]
        if hand is not None and field in hand:
            return True
    return False


def _export_object_trajectory(
    optimizer: Any,
    frame_ids: np.ndarray,
    timestamps: Optional[np.ndarray],
    out_path: Path,
) -> None:
    part_deltas = to_numpy_safe(getattr(optimizer, "part_deltas").detach())
    T_objreg_objinit = to_numpy_safe(getattr(optimizer, "T_objreg_objinit", None))
    T_world_objinit = to_numpy_safe(getattr(optimizer, "T_world_objinit", None))
    init_p2o = to_numpy_safe(getattr(optimizer, "init_p2o", None))

    arrays: dict[str, np.ndarray] = {
        "frame_ids": frame_ids,
        "part_deltas_wxyz_xyz": np.asarray(part_deltas),
        "coordinate_frame_notes": np.asarray(_coordinate_frame_notes()),
    }
    if timestamps is not None:
        arrays["timestamps"] = timestamps
    if T_objreg_objinit is not None:
        arrays["T_objreg_objinit_wxyz_xyz"] = np.asarray(T_objreg_objinit)
    if T_world_objinit is not None:
        arrays["T_world_objinit_wxyz_xyz"] = np.asarray(T_world_objinit)
    if init_p2o is not None:
        arrays["init_p2o_wxyz_xyz"] = np.asarray(init_p2o)

    T_obj_world = _compose_if_available(T_world_objinit, T_objreg_objinit)
    if T_obj_world is not None:
        arrays["T_obj_world"] = T_obj_world

    T_part_world = _compute_part_world_mats(optimizer, T_world_objinit, T_objreg_objinit, init_p2o, part_deltas)
    if T_part_world is not None:
        arrays["T_part_world"] = T_part_world

    np.savez_compressed(out_path, **arrays)


def _compute_part_world_mats(
    optimizer: Any,
    T_world_objinit: Any,
    T_objreg_objinit: Any,
    init_p2o: Any,
    part_deltas: Any,
) -> Optional[np.ndarray]:
    if T_world_objinit is None or T_objreg_objinit is None or part_deltas is None:
        return None
    part_delta_mats = _wxyz_xyz_to_matrix(np.asarray(part_deltas))
    T_world_objinit_mats = _wxyz_xyz_to_matrix(np.asarray(T_world_objinit))
    T_objreg_objinit_mats = _wxyz_xyz_to_matrix(np.asarray(T_objreg_objinit))
    object_mode = str(getattr(getattr(optimizer, "object_mode", ""), "name", getattr(optimizer, "object_mode", "")))

    num_frames, num_parts = part_delta_mats.shape[:2]
    T_part_world = np.full((num_frames, num_parts, 4, 4), np.nan, dtype=np.float32)

    if "RIGID_OBJECTS" in object_mode:
        for part_idx in range(num_parts):
            base = T_world_objinit_mats[part_idx] @ T_objreg_objinit_mats[part_idx]
            T_part_world[:, part_idx] = base @ part_delta_mats[:, part_idx]
        return T_part_world

    if init_p2o is None:
        return None
    init_p2o_mats = _wxyz_xyz_to_matrix(np.asarray(init_p2o))
    base = T_world_objinit_mats.reshape(-1, 4, 4)[0] @ T_objreg_objinit_mats.reshape(-1, 4, 4)[0]
    for part_idx in range(num_parts):
        # Assumption: RSRD stores part deltas in the object-registered frame.
        T_part_world[:, part_idx] = base @ init_p2o_mats[part_idx] @ part_delta_mats[:, part_idx]
    return T_part_world


def _compose_if_available(a: Any, b: Any) -> Optional[np.ndarray]:
    if a is None or b is None:
        return None
    a_mat = _wxyz_xyz_to_matrix(np.asarray(a))
    b_mat = _wxyz_xyz_to_matrix(np.asarray(b))
    return a_mat @ b_mat


def _wxyz_xyz_to_matrix(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    original_shape = vec.shape[:-1]
    flat = vec.reshape(-1, 7)
    quat = flat[:, :4]
    trans = flat[:, 4:]
    quat = quat / np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    mats = np.zeros((flat.shape[0], 4, 4), dtype=np.float32)
    mats[:, 0, 0] = 1 - 2 * (y * y + z * z)
    mats[:, 0, 1] = 2 * (x * y - z * w)
    mats[:, 0, 2] = 2 * (x * z + y * w)
    mats[:, 1, 0] = 2 * (x * y + z * w)
    mats[:, 1, 1] = 1 - 2 * (x * x + z * z)
    mats[:, 1, 2] = 2 * (y * z - x * w)
    mats[:, 2, 0] = 2 * (x * z - y * w)
    mats[:, 2, 1] = 2 * (y * z + x * w)
    mats[:, 2, 2] = 1 - 2 * (x * x + y * y)
    mats[:, :3, 3] = trans
    mats[:, 3, 3] = 1
    return mats.reshape(*original_shape, 4, 4)


def _camera_info_from_metadata(extra_metadata: dict[str, Any]) -> dict[str, Any]:
    camera_intrinsics = extra_metadata.get("camera_intrinsics") or {}
    fx = camera_intrinsics.get("fx")
    fy = camera_intrinsics.get("fy")
    cx = camera_intrinsics.get("cx")
    cy = camera_intrinsics.get("cy")
    K = None
    if None not in (fx, fy, cx, cy):
        K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    return {
        "image_width": camera_intrinsics.get("width"),
        "image_height": camera_intrinsics.get("height"),
        "intrinsics_K": K,
        "camera_pose_extrinsics": None,
        "coordinate_convention": (
            "Video camera uses the Nerfstudio/OpenGL camera created by "
            "get_ns_camera_at_origin during tracking. Exported hand coordinates "
            "are saved in the RSRD object-registration frame."
        ),
        "notes": (
            "Extrinsics are null because the demo camera is represented as the "
            "tracking camera at origin; object/world registration is stored in "
            "object_trajectory.npz."
        ),
    }


def _coordinate_frame_notes() -> str:
    return (
        "Raw *_wxyz_xyz arrays use RSRD's quaternion+translation format. "
        "hands_info entries are transformed into the RSRD object-registration "
        "frame by RigidGroupOptimizer.detect_hands. T_obj_world and "
        "T_part_world are best-effort homogeneous transforms derived from "
        "tracker state; for multi-rigid objects T_obj_world is per object."
    )
