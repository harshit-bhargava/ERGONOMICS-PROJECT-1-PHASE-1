"""Sample one video or synchronized left, right, and front recordings."""
from contextlib import ExitStack
import html
import math
from pathlib import Path
import json

import cv2
from analysis.video_rula import (
    classify_posture,
    infer_posture_adjustments,
    weighted_summary,
)


ASSUMPTIONS = (
    "Automated estimate from sampled 2D pose angles. "
    "Wrist twist and carried load are entered once for this task and applied to every "
    "sample. Muscle use and load pattern are estimated from sampled angle movement. "
    "Frontal-view shoulder and lateral-bend adjustments are estimated from landmarks. "
    "Support, twisting, and some out-of-plane adjustments cannot be established "
    "reliably from 2D video and are not added automatically. Each sample represents "
    "the time until the next sample; the highest scorable side is used. The supplied "
    "load table leaves under-5-lb static/repeated and over-20-lb intermittent loads "
    "unspecified; these cases use force points 0 and 3 respectively and should be reviewed."
)


def build_intervals(duration, interval_seconds=None, snapshot_count=None):
    if duration <= 0:
        raise ValueError("The video has no usable duration.")
    if (interval_seconds is None) == (snapshot_count is None):
        raise ValueError("Choose either a sampling interval or a snapshot count.")
    if interval_seconds is not None:
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("The interval must be greater than zero.")
        starts = []
        point = 0.0
        while point < duration:
            starts.append(point)
            point += interval_seconds
    else:
        if not isinstance(snapshot_count, int) or snapshot_count < 1:
            raise ValueError("Snapshot count must be a positive whole number.")
        starts = [duration * index / snapshot_count for index in range(snapshot_count)]
    return [(start, min(starts[index + 1] if index + 1 < len(starts) else duration, duration))
            for index, start in enumerate(starts)]


def _task_estimate(intervals, index, side):
    """Estimate static holding and repetitive action from sampled joint motion."""
    prefix = "l" if side == "left" else "r"
    arm_key = f"{prefix}_upper_arm_relative_to_trunk_deg"
    elbow_key = f"{prefix}_elbow_flexion_deg"
    valid = [
        item.get("posture_angles", {}).get(side)
        for item in intervals
    ]
    signal = [
        (angles.get(elbow_key) if angles else None)
        for angles in valid
    ]
    if sum(isinstance(value, (int, float)) for value in signal) < 3:
        signal = [angles.get(arm_key) if angles else None for angles in valid]

    reversals = 0
    direction = 0
    extreme = None
    previous = None
    for value in signal:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            previous = None
            direction = 0
            extreme = None
            continue
        if previous is None:
            previous = value
            extreme = value
            continue
        delta = value - previous
        if abs(delta) < 5:
            previous = value
            continue
        next_direction = 1 if delta > 0 else -1
        if direction and next_direction != direction and extreme is not None:
            if abs(value - extreme) >= 15:
                reversals += 1
                extreme = value
        elif extreme is None or abs(value - extreme) > abs(previous - extreme):
            extreme = value
        direction = next_direction
        previous = value

    total_seconds = sum(item["duration"] for item in intervals)
    cycles = reversals / 2.0
    actions_per_minute = cycles * 60.0 / total_seconds if total_seconds else 0.0

    def posture_is_stable(left_index, right_index):
        left_angles = valid[left_index]
        right_angles = valid[right_index]
        if not left_angles or not right_angles:
            return False
        keys = (arm_key, elbow_key, "trunk_inclination_from_vertical_deg")
        comparisons = [
            (left_angles.get(key), right_angles.get(key)) for key in keys
        ]
        available = [
            (left, right) for left, right in comparisons
            if isinstance(left, (int, float)) and isinstance(right, (int, float))
        ]
        return len(available) >= 2 and all(abs(left - right) <= 10 for left, right in available)

    start = index
    while start > 0 and posture_is_stable(start - 1, start):
        start -= 1
    end = index
    while end + 1 < len(intervals) and posture_is_stable(end, end + 1):
        end += 1
    held_seconds = sum(intervals[position]["duration"] for position in range(start, end + 1))
    held_minutes = held_seconds / 60.0 if held_seconds > 60.0 else 0.0
    if actions_per_minute > 4.0:
        load_mode = "repeated"
    elif held_seconds > 60.0:
        load_mode = "static"
    else:
        load_mode = "intermittent"
    return {
        "held_static_minutes": held_minutes,
        "repeated_actions_per_minute": actions_per_minute,
        "load_mode": load_mode,
    }


def _report_panel(summary, intervals, camera_layout, rula_factors):
    mean = summary["weighted_mean"]
    score_text = "Unavailable" if mean is None else f"{mean:.2f}"
    rating_text = (
        "No RULA rating: no samples were scorable."
        if mean is None
        else (
            f'Nearest whole-number score: {summary["weighted_mean_nearest_integer"]} · '
            f'{html.escape(summary["weighted_mean_risk_level"])} · '
            f'{html.escape(summary["weighted_mean_action"])}'
        )
    )
    urgency_bands = [
        ("1–2", "Negligible", "Acceptable if not maintained or repeated for long periods.", "#2e8b57", 1, 2),
        ("3–4", "Low", "Investigate further.", "#d4a017", 3, 4),
        ("5–6", "Medium", "Investigate further and change soon.", "#e87524", 5, 6),
        ("7", "High", "Investigate and change immediately.", "#c62828", 7, 7),
    ]
    current_score = summary["weighted_mean_nearest_integer"]
    urgency_rows = "".join(
        '<tr style="background:' + color + ';color:white;font-weight:'
        + ('700' if current_score is not None and low <= current_score <= high else '400')
        + '"><td>' + band + '</td><td>' + level + '</td><td>' + advice + '</td></tr>'
        for band, level, advice, color, low, high in urgency_bands
    )
    posture_rows = "".join(
        f'<tr><td>{item["score"]}</td><td>{item["seconds"]:.2f}</td>'
        f'<td>{item["percent"]:.1f}%</td></tr>'
        for item in summary["postures"]
    ) or '<tr><td colspan="6">No scorable samples</td></tr>'
    sample_rows = "".join(
        f'<tr><td>{item["start"]:.2f}–{item["end"]:.2f}s</td>'
        f'<td>{item["score"] if item["score"] is not None else "Unscored"}</td>'
        f'<td>{item["side"] or "—"}</td>'
        f'<td>{item.get("group_a_score", "—")}</td>'
        f'<td>{item.get("group_b_score", "—")}</td><td>'
        + "".join(
            f'<figure style="display:inline-block;margin:4px"><figcaption>{html.escape(view)}</figcaption>'
            f'<img loading="lazy" width="220" src="{html.escape(filename)}"></figure>'
            for view, filename in item["views"].items()
        )
        + '</td></tr>' for item in intervals
    )
    return (
        '<section class="section"><h2>Time-weighted RULA estimate</h2>'
        f'<p><strong>Weighted mean final RULA score: {score_text}</strong></p>'
        f'<p>{rating_text}</p>'
        '<h3>RULA urgency guide</h3><table><thead><tr><th>Score</th><th>Risk</th><th>Action</th></tr></thead>'
        f'<tbody>{urgency_rows}</tbody></table>'
        '<h3>Posture exposure</h3><table><thead><tr><th>Final RULA</th>'
        '<th>Duration (s)</th><th>Share of scored time</th>'
        f'</tr></thead><tbody>{posture_rows}</tbody></table>'
        '<h3>Sampled video views</h3><table><thead><tr><th>Interval</th><th>Final RULA</th>'
        '<th>Side</th><th>Group A</th><th>Group B</th>'
        f'<th>Views</th></tr></thead><tbody>{sample_rows}</tbody></table>'
        '</section>'
    )



def impute_missing_posture_angles(intervals):
    """Fill missing per-side angle values with that angle's mean across samples."""
    for side in ("left", "right"):
        angle_names = {
            name
            for item in intervals
            for name, value in item.get("posture_angles", {}).get(side, {}).items()
            if isinstance(value, (int, float)) and math.isfinite(value)
        }
        means = {}
        for name in angle_names:
            values = [
                item.get("posture_angles", {}).get(side, {}).get(name)
                for item in intervals
            ]
            valid = [value for value in values
                     if isinstance(value, (int, float)) and math.isfinite(value)]
            if valid:
                means[name] = sum(valid) / len(valid)
        for item in intervals:
            posture = item.setdefault("posture_angles", {}).setdefault(side, {})
            for name, mean in means.items():
                value = posture.get(name)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    posture[name] = mean
    return intervals


def analyze_session(paths, estimator, hand_tracker, visualizer, analyze_frame,
                    reporter, interval_seconds=None, snapshot_count=None, offsets=None,
                    progress_callback=None):
    offsets = offsets or dict.fromkeys(paths, 0.0)
    with ExitStack() as stack:
        clips = {}
        for view, path in paths.items():
            cap = cv2.VideoCapture(str(path))
            stack.callback(cap.release)
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps <= 0 or count <= 0:
                raise ValueError(f"Could not read the {view} video.")
            clips[view] = {"capture": cap, "fps": fps, "count": count,
                           "duration": count / fps - offsets.get(view, 0)}
        duration = min(clip["duration"] for clip in clips.values())
        windows = build_intervals(duration, interval_seconds, snapshot_count)
        for view, clip in clips.items():
            sampled_frames = [
                round((start + offsets.get(view, 0)) * clip["fps"])
                for start, _end in windows
            ]
            if len(set(sampled_frames)) != len(sampled_frames):
                raise ValueError(
                    "The selected sampling rate is faster than the usable frame "
                    f"rate in the {view} video. Choose fewer samples or a longer interval."
                )
        intervals = []
        report_paths = []
        triptych = False
        if len(clips) == 1 and hasattr(estimator, "estimate_all"):
            clip = clips["single"]
            probe_times = sorted({0.0, duration * 0.5, duration * 0.8})
            if progress_callback:
                progress_callback(0, len(windows), "detecting view layout")
            for probe_time in probe_times:
                if progress_callback:
                    progress_callback(
                        0,
                        len(windows),
                        "checking for 3 side-by-side views",
                    )
                cap = clip["capture"]
                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    min(round(probe_time * clip["fps"]), clip["count"] - 1),
                )
                ok, probe = cap.read()
                if not ok:
                    continue
                people = estimator.estimate_all(probe)
                centers = []
                for person in people:
                    left_shoulder = person.get(5)
                    right_shoulder = person.get(6)
                    if left_shoulder is not None and right_shoulder is not None:
                        center_x = (left_shoulder.x + right_shoulder.x) / 2
                        centers.append(min(2, max(0, int(center_x * 3))))
                if {0, 1, 2}.issubset(set(centers)):
                    triptych = True
                    break

        for index, (start, end) in enumerate(windows, 1):
            views = {}
            angles_by_view = {}
            processed_views = {}
            for view, clip in clips.items():
                frame_number = round((start + offsets.get(view, 0)) * clip["fps"])
                frame_number = min(max(0, frame_number), clip["count"] - 1)
                cap = clip["capture"]
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = cap.read()
                if not ok:
                    continue
                if triptych:
                    height, width = frame.shape[:2]
                    boundaries = (0, width // 3, (2 * width) // 3, width)
                    frame_views = {
                        "left": frame[:, boundaries[0]:boundaries[1]],
                        "front": frame[:, boundaries[1]:boundaries[2]],
                        "right": frame[:, boundaries[2]:boundaries[3]],
                    }
                else:
                    frame_views = {"single": frame}

                for view_name, view_frame in frame_views.items():
                    if progress_callback:
                        progress_callback(index, len(windows), f"{view_name} view")
                    points, angles, display = analyze_frame(
                        view_frame, estimator, hand_tracker, visualizer
                    )
                    angles_by_view[view_name] = angles
                    processed_views[view_name] = (view_frame, points, angles)
                    image_path = reporter._output_dir / f"frame_{index:04d}_{view_name}.jpg"
                    if not cv2.imwrite(str(image_path), display):
                        raise OSError(f"Could not save the annotated {view_name} sample image.")
                    views[view_name] = image_path.name
            posture_angles = {}
            adjustments_by_side = {}
            for side in ("left", "right"):
                view_name = side if triptych else "single"
                if view_name in angles_by_view:
                    posture_angles[side] = angles_by_view[view_name]
                    modifier_view = "front" if triptych else "single"
                    modifier_data = processed_views.get(modifier_view)
                    if modifier_data:
                        modifier_frame, modifier_points, _modifier_angles = modifier_data
                        frame_height, frame_width = modifier_frame.shape[:2]
                        adjustments_by_side[side] = infer_posture_adjustments(
                            modifier_points,
                            side,
                            (frame_width, frame_height),
                            force_frontal=True if triptych else None,
                        )
            intervals.append({
                "start": start, "end": end, "duration": end-start,
                "score": None,
                "side": None,
                "components": {},
                "posture_angles": posture_angles,
                "posture_adjustments": adjustments_by_side,
                "views": views,
            })
            report_view = "front" if triptych else "single"
            if report_view not in processed_views and processed_views:
                report_view = "front" if triptych else next(iter(processed_views))
            if report_view in processed_views:
                report_frame, report_points, report_angles = processed_views[report_view]
                _, report_path = reporter.save_snapshot(
                    report_frame,
                    index,
                    report_points,
                    report_angles,
                    "video",
                    Path(next(iter(paths.values()))).name,
                    start,
                )
                report_paths.append(report_path)

        impute_missing_posture_angles(intervals)
        return {"intervals": intervals, "report_paths": report_paths,
                "source_type": "video", "source_name": " + ".join(Path(path).name for path in paths.values()),
                "camera_layout": "three side-by-side views" if triptych else "single view",
                "offsets": offsets}


def finalize_session(session, reporter, rula_factors):
    if rula_factors.get("wrist_twist_score") not in (1, 2):
        raise ValueError("Wrist twist is required.")
    load_lbs = float(rula_factors["load_lbs"])
    if not math.isfinite(load_lbs) or load_lbs < 0:
        raise ValueError("Carried load must be finite and non-negative.")
    intervals = session["intervals"]
    for index, item in enumerate(intervals):
        side_results = {}
        candidates = []
        for side, angles in item["posture_angles"].items():
            task = _task_estimate(intervals, index, side)
            result = classify_posture(
                angles,
                side,
                wrist_twist_score=rula_factors["wrist_twist_score"],
                load_lbs=load_lbs,
                load_mode=task["load_mode"],
                held_static_minutes=task["held_static_minutes"],
                repeated_actions_per_minute=task["repeated_actions_per_minute"],
                posture_adjustments=item["posture_adjustments"].get(side),
            )
            if result:
                result_data = result.to_dict()
                side_results[side] = result_data
                candidates.append(result)
        best = max(candidates, key=lambda result: result.final_rula_score) if candidates else None
        item["side_results"] = side_results
        if best:
            item["score"] = best.final_rula_score
            item["side"] = best.side
            item["components"] = best.adjusted_component_scores
            item["group_a_score"] = best.final_wrist_arm_score
            item["group_b_score"] = best.final_neck_trunk_leg_score

    summary = weighted_summary(intervals)
    report = reporter.generate_html_summary(
        session["report_paths"], session["source_type"], session["source_name"],
        extra_html=_report_panel(summary, intervals, session["camera_layout"], rula_factors),
        include_rula_form=False,
    )
    (report.parent / "rula_time_weighted.json").write_text(json.dumps({
        "summary": summary, "samples": intervals, "alignment_offsets_seconds": session["offsets"],
        "detected_camera_layout": session["camera_layout"],
        "task_factors": rula_factors,
        "assumptions": ASSUMPTIONS,
    }, indent=2), encoding="utf-8")
    return report
