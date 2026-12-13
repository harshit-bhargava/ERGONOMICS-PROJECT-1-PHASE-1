"""Automatic RULA estimates and duration weighting for sampled video postures."""
from collections import defaultdict
import math

from analysis.rula_scoring import RULAObservation, score_rula


def infer_posture_adjustments(points, side, image_size, force_frontal=None):
    """Estimate visible RULA adjustments from a frontal pose when possible."""
    flags = {
        "shoulder_raised": False,
        "upper_arm_abducted": False,
        "arm_across_midline_or_out_to_side": False,
        "neck_side_bent": False,
        "trunk_side_bent": False,
    }
    if not points:
        return flags
    width, height = image_size

    def point(index):
        value = points.get(index)
        if value is None or getattr(value, "visibility", 0.0) < 0.35:
            return None
        return (float(value.x) * width, float(value.y) * height)

    left_shoulder, right_shoulder = point(5), point(6)
    left_hip, right_hip = point(11), point(12)
    if not all((left_shoulder, right_shoulder, left_hip, right_hip)):
        return flags
    shoulder_mid = ((left_shoulder[0] + right_shoulder[0]) / 2,
                    (left_shoulder[1] + right_shoulder[1]) / 2)
    hip_mid = ((left_hip[0] + right_hip[0]) / 2,
               (left_hip[1] + right_hip[1]) / 2)
    torso_height = math.hypot(shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1])
    shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
    is_frontal = force_frontal
    if is_frontal is None:
        is_frontal = shoulder_width / max(torso_height, 1.0) >= 0.28
    if not is_frontal:
        return flags

    shoulder = left_shoulder if side == "left" else right_shoulder
    opposite_shoulder = right_shoulder if side == "left" else left_shoulder
    elbow = point(7 if side == "left" else 8)
    wrist = point(9 if side == "left" else 10)
    shoulder_raise_threshold = max(8.0, torso_height * 0.08)
    flags["shoulder_raised"] = (
        shoulder[1] + shoulder_raise_threshold < opposite_shoulder[1]
    )

    if elbow is not None:
        arm_dx = abs(elbow[0] - shoulder[0])
        arm_length = math.hypot(elbow[0] - shoulder[0], elbow[1] - shoulder[1])
        flags["upper_arm_abducted"] = arm_length > 1 and arm_dx / arm_length >= 0.35

    body_mid_x = shoulder_mid[0]
    anatomical_outward_sign = 1 if shoulder[0] > body_mid_x else -1
    if wrist is not None:
        across = (wrist[0] - body_mid_x) * anatomical_outward_sign < -max(5.0, shoulder_width * 0.06)
        out_to_side = (wrist[0] - shoulder[0]) * anatomical_outward_sign > max(8.0, torso_height * 0.12)
        flags["arm_across_midline_or_out_to_side"] = across or out_to_side

    trunk_angle = math.degrees(math.atan2(abs(shoulder_mid[0] - hip_mid[0]),
                                          max(abs(shoulder_mid[1] - hip_mid[1]), 1.0)))
    flags["trunk_side_bent"] = trunk_angle > 10.0
    nose, neck = point(0), point(17)
    if nose is not None and neck is not None:
        neck_angle = math.degrees(math.atan2(abs(nose[0] - neck[0]),
                                             max(abs(nose[1] - neck[1]), 1.0)))
        flags["neck_side_bent"] = neck_angle > 10.0
    return flags


def classify_posture(
    angles,
    side,
    wrist_twist_score=1,
    load_lbs=0.0,
    load_mode="intermittent",
    held_static_minutes=0.0,
    repeated_actions_per_minute=0.0,
    posture_adjustments=None,
):
    """Estimate one side's RULA score from available image-plane angles."""
    prefix = "l" if side == "left" else "r"
    arm = angles.get(f"{prefix}_upper_arm_relative_to_trunk_deg")
    elbow = angles.get(f"{prefix}_elbow_flexion_deg")
    trunk = angles.get("trunk_inclination_from_vertical_deg")
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (arm, elbow, trunk)):
        return None

    arm = abs(arm)
    trunk = abs(trunk)
    wrist = angles.get(f"{prefix}_wrist_deviation_deg")
    if not isinstance(wrist, (int, float)) or not math.isfinite(wrist):
        # COCO body pose lacks hand direction; use neutral wrist when hand
        # tracking misses, while scoring the visible arm/elbow/trunk posture.
        wrist = 0.0
    head = angles.get("head_to_trunk_relative_deg")
    neck = 1
    if isinstance(head, (int, float)) and math.isfinite(head):
        neck_bend = abs(abs(head) - 90)
        neck = 4 if abs(head) < 85 else 3 if neck_bend > 20 else 2 if neck_bend > 10 else 1

    posture_adjustments = posture_adjustments or {}
    observation = RULAObservation(
        upper_arm_score=1 if arm <= 20 else 2 if arm <= 45 else 3 if arm <= 90 else 4,
        lower_arm_score=1 if 60 <= elbow <= 100 else 2,
        wrist_score=1 if wrist < 1 else 2 if wrist <= 15 else 3,
        wrist_twist_score=int(wrist_twist_score),
        neck_score=neck,
        trunk_score=1 if trunk < 5 else 2 if trunk <= 20 else 3 if trunk <= 60 else 4,
        legs_and_feet_supported=True,
        shoulder_raised=posture_adjustments.get("shoulder_raised", False),
        upper_arm_abducted=posture_adjustments.get("upper_arm_abducted", False),
        arm_across_midline_or_out_to_side=posture_adjustments.get(
            "arm_across_midline_or_out_to_side", False
        ),
        neck_side_bent=posture_adjustments.get("neck_side_bent", False),
        trunk_side_bent=posture_adjustments.get("trunk_side_bent", False),
        held_static_minutes=float(held_static_minutes),
        repeated_actions_per_minute=float(repeated_actions_per_minute),
        load_lbs=float(load_lbs),
        load_mode=load_mode,
        side=side,
        posture_note="Automatic sampled-video estimate; see report assumptions.",
    )
    return score_rula(observation)


def weighted_summary(intervals):
    """Compute duration-weighted RULA and combine identical sampled categories."""
    groups = defaultdict(float)
    covered = 0.0
    total = sum(item["duration"] for item in intervals)
    weighted_sum = 0.0
    for item in intervals:
        if item["score"] is None:
            continue
        duration = item["duration"]
        covered += duration
        weighted_sum += duration * item["score"]
        # Aggregate the same final RULA posture score across the entire task.
        # Intermediate scores can vary slightly while the final posture score repeats.
        key = item["score"]
        groups[key] += duration
    postures = [
        {"score": score, "seconds": seconds,
         "percent": (seconds / covered * 100 if covered else 0)}
        for score, seconds in groups.items()
    ]
    weighted_mean = weighted_sum / covered if covered else None
    rounded_score = math.floor(weighted_mean + 0.5) if weighted_mean is not None else None
    if rounded_score is None:
        risk_level = action = None
    elif rounded_score <= 2:
        risk_level, action = "Negligible", "Acceptable if not maintained or repeated for long periods."
    elif rounded_score <= 4:
        risk_level, action = "Low", "Investigate further."
    elif rounded_score <= 6:
        risk_level, action = "Medium", "Investigate further and change soon."
    else:
        risk_level, action = "High", "Investigate and change immediately."
    return {
        "weighted_mean": weighted_mean,
        "weighted_mean_nearest_integer": rounded_score,
        "weighted_mean_risk_level": risk_level,
        "weighted_mean_action": action,
        "weighted_sum": weighted_sum,
        "scored_seconds": covered,
        "total_seconds": total,
        "unscored_seconds": total - covered,
        "postures": sorted(postures, key=lambda item: item["seconds"], reverse=True),
    }
