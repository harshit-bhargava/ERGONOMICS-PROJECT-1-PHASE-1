"""Entry point for live-camera and uploaded-video pose analysis."""

from pathlib import Path
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
import math
import webbrowser

import cv2
import numpy as np

import config
from analysis.joint_angles import compute_all_joint_angles
from capture.camera_handler import CameraHandler
from output.report_generator import ReportGenerator
from output.visualizer import SkeletonVisualizer
from pose.hand_estimator import MediaPipeHandTracker
from pose.pose_estimator import YOLOSkeletonEstimator


def choose_video_file() -> str | None:
    """Open the native video picker for the current operating system."""
    if sys.platform == "darwin":
        picker_script = (
            'POSIX path of (choose file with prompt '
            '"Select a video to analyze" of type {"public.movie"})'
        )
        try:
            result = subprocess.run(
                ["osascript", "-e", picker_script],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            print("[ERROR] macOS osascript was not found.")
            return None
        return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            selected_path = filedialog.askopenfilename(
                parent=root,
                title="Select a video to analyze",
                filetypes=(
                    (
                        "Video files",
                        "*.mp4 *.mov *.avi *.mkv *.m4v *.wmv *.mpeg *.mpg",
                    ),
                    ("All files", "*.*"),
                ),
            )
        finally:
            root.destroy()
        return selected_path or None
    except Exception as error:
        print(f"[ERROR] Could not open the video picker: {error}")
        return None


def _setup_screen(title, fields, button="Continue"):
    """Small numeric-entry dialog; all window events stay on the main thread."""
    window = "Ergonomics Analysis - Setup"
    values = ["" for _ in fields]
    active = 0
    clicked = [None]
    error = ""
    height = 180 + len(fields) * 100
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0] = (x, y)
    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            image = np.full((height, 1040, 3), 248, dtype=np.uint8)
            cv2.putText(image, title, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 45, 35), 2)
            for i, (label, validator) in enumerate(fields):
                y = 75 + i * 100
                cv2.putText(image, label, (24, y), cv2.FONT_HERSHEY_SIMPLEX, .52, (40, 40, 40), 1)
                cv2.rectangle(image, (24, y+10), (1000, y+55), (35, 130, 65) if active == i else (150,150,150), 2)
                cv2.putText(image, values[i] + ("|" if active == i else ""), (36,y+42), cv2.FONT_HERSHEY_SIMPLEX,.7,(30,30,30),2)
            cv2.rectangle(image,(24,height-65),(340,height-15),(40,115,45),-1)
            cv2.putText(image,button,(40,height-32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.putText(image,error,(360,height-30),cv2.FONT_HERSHEY_SIMPLEX,.48,(30,30,200),1)
            cv2.imshow(window,image)
            key = cv2.waitKey(25) & 0xFF
            submit = key in (10,13)
            if clicked[0]:
                x,y=clicked[0]; clicked[0]=None
                if 24 <= x <= 1000 and 85 <= y < 75+len(fields)*100:
                    active = min((y-85)//100,len(fields)-1)
                submit = submit or (24 <= x <= 340 and height-65 <= y <= height-15)
            if key == 27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return None
            if key == 9:
                active = (active+1)%len(fields)
            elif key in (8,127):
                values[active]=values[active][:-1]
            elif key in b"0123456789.":
                values[active]+=chr(key)
            if submit:
                try:
                    numbers = [float(value) for value in values]
                    for i,(number,(_,validator)) in enumerate(zip(numbers,fields)):
                        if not math.isfinite(number) or not validator(number):
                            active=i
                            raise ValueError()
                    return numbers
                except ValueError:
                    error="Complete every field with a valid value."
    finally:
        cv2.destroyWindow(window)


def choose_input_mode():
    window="Ergonomics Analysis - Choose Source"
    selected=[None]
    cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
    def mouse(event,x,y,flags,param):
        if event == cv2.EVENT_LBUTTONDOWN and 130 <= y <= 230:
            if 30 <= x <= 440: selected[0]="live"
            elif 480 <= x <= 890: selected[0]="video"
    cv2.setMouseCallback(window,mouse)
    try:
        while selected[0] is None:
            image=np.full((280,920,3),248,dtype=np.uint8)
            cv2.putText(image,"Choose an analysis source",(150,65),cv2.FONT_HERSHEY_SIMPLEX,1,(30,40,30),2)
            for x,label in ((30,"Live Camera"),(480,"Upload Video")):
                cv2.rectangle(image,(x,130),(x+410,230),(40,115,45),-1)
                cv2.putText(image,label,(x+65,190),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2)
            cv2.imshow(window,image)
            key=cv2.waitKey(25)&0xFF
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: return None
            if key==ord("1"): selected[0]="live"
            if key==ord("2"): selected[0]="video"
        return selected[0]
    finally:
        cv2.destroyWindow(window)


def finish_assessment(session, reporter):
    """Both capture modes must collect fresh task inputs before any final score."""
    from video_session import finalize_session
    if not session["intervals"]:
        print("[INFO] No samples captured.")
        return
    values = _setup_screen("Capture complete - wrist and carried load", [
        ("Wrist twist: 1 = mid-range, 2 = at or near end of rotation", lambda v:v in (1,2)),
        ("Carried weight in pounds (enter 0 for no load)", lambda v:v>=0),
    ], "Calculate RULA")
    if values is None:
        print("[INFO] Assessment cancelled; captured snapshots remain saved.")
        return
    factors={"wrist_twist_score":int(values[0]),"load_lbs":values[1]}
    summary_path=finalize_session(session,reporter,factors)
    print(f"[INFO] HTML summary saved: {summary_path.resolve()}")
    webbrowser.open(summary_path.resolve().as_uri())


def analyze_frame(frame_bgr, estimator, hand_tracker, visualizer):
    """Run pose, hand, angle, and overlay processing on one frame."""
    keypoints = estimator.estimate(frame_bgr)
    hand_keypoints = hand_tracker.process_frame(
        frame_bgr,
        body_keypoints=keypoints,
    )

    joint_angles = {}
    if keypoints:
        height, width = frame_bgr.shape[:2]
        pixel_keypoints = {
            index: replace(point, x=point.x * width, y=point.y * height)
            for index, point in keypoints.items()
        }
        pixel_hands = {
            name: (point[0] * width, point[1] * height)
            for name, point in hand_keypoints.items()
        }
        joint_angles = compute_all_joint_angles(
            pixel_keypoints,
            hand_keypoints=pixel_hands,
        )

    display_frame = frame_bgr.copy()
    if keypoints:
        display_frame = visualizer.draw_skeleton(
            display_frame,
            keypoints,
            hand_keypoints=hand_keypoints,
        )
        display_frame = visualizer.draw_joint_angles(
            display_frame,
            keypoints,
            joint_angles,
            hand_keypoints=hand_keypoints,
        )

    return keypoints, joint_angles, display_frame


def show_progress(message: str, detail: str = "") -> None:
    """Keep a visible status window while models or videos are processed."""
    canvas = np.full((220, 820, 3), 248, dtype=np.uint8)
    cv2.putText(
        canvas, message[:72], (28, 85), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (35, 80, 45), 2, cv2.LINE_AA,
    )
    if detail:
        cv2.putText(
            canvas, detail[:90], (28, 135), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (75, 75, 75), 1, cv2.LINE_AA,
        )
    cv2.imshow("Ergonomics Analysis - Progress", canvas)
    cv2.waitKey(1)


def run_live_camera(
    estimator, hand_tracker, visualizer, reporter, interval_seconds: float
) -> None:
    """Capture timed samples, then collect inputs for the shared assessment."""
    cv2.destroyWindow("Ergonomics Analysis - Progress")
    camera = CameraHandler(interval_seconds=interval_seconds)

    if not camera.is_open:
        print("[ERROR] Camera initialization failed.")
        camera.release()
        return

    print(
        f"[INFO] Live snapshots are saved every "
        f"{interval_seconds:g} seconds."
    )
    print("[INFO] Press S to save a snapshot. Press Q to quit.")
    report_paths = []
    intervals = []
    started = time.monotonic()

    try:
        while True:
            frame_raw, elapsed_time, trigger_snapshot = camera.read_frame()
            if frame_raw is None:
                print("[ERROR] Could not read a frame from the camera.")
                break

            keypoints, joint_angles, display_frame = analyze_frame(
                frame_raw,
                estimator,
                hand_tracker,
                visualizer,
            )

            if trigger_snapshot or not intervals:
                sample_time = time.monotonic() - started if intervals else 0.0
                _image_path, report_path = reporter.save_snapshot(
                    frame_bgr=frame_raw,
                    snapshot_index=len(intervals)+1,
                    keypoints=keypoints,
                    joint_angles=joint_angles,
                    source_type="live",
                    source_time_seconds=sample_time,
                )
                report_paths.append(report_path)
                from analysis.video_rula import infer_posture_adjustments
                if intervals:
                    intervals[-1]["end"] = sample_time
                    intervals[-1]["duration"] = sample_time - intervals[-1]["start"]
                intervals.append({"start":sample_time,"end":sample_time,"duration":0.0,
                    "score":None,"side":None,"components":{},
                    "posture_angles":{side:joint_angles for side in ("left","right")},
                    "posture_adjustments":{side:infer_posture_adjustments(keypoints,side,(frame_raw.shape[1],frame_raw.shape[0])) for side in ("left","right")},
                    "views":{"single":_image_path.name}})
                camera.trigger_flash()

            countdown = max(
                0.0,
                interval_seconds - elapsed_time,
            )
            display_frame = visualizer.draw_hud(
                frame=display_frame,
                countdown_sec=countdown,
                is_flash_active=camera.is_flash_active,
                is_tracked=keypoints is not None,
            )

            cv2.imshow(config.WINDOW_TITLE, display_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("s"):
                camera.force_snapshot()

    finally:
        capture_end = time.monotonic() - started
        camera.release()
        cv2.destroyAllWindows()

    if intervals:
        intervals[-1]["end"] = capture_end
        intervals[-1]["duration"] = intervals[-1]["end"]-intervals[-1]["start"]
    finish_assessment({"intervals":intervals,"report_paths":report_paths,
        "source_type":"live","source_name":"Live camera","camera_layout":"single view","offsets":{}},reporter)


def run_video_file(
    video_paths: dict[str, str],
    interval_seconds: float,
) -> None:
    """Load models and analyze video in a worker while the UI stays responsive."""
    from video_session import analyze_session

    state = {
        "message": "Starting video analysis",
        "detail": "Loading the pose and hand models",
    }

    def update_progress(sample, total, view):
        if sample <= 0:
            message = "Detecting camera layout"
        else:
            message = f"Analyzing sample {sample} of {total}"
        state["message"] = message
        state["detail"] = f"Every {interval_seconds:g}s - {view}"

    def analyze_in_background():
        estimator = None
        hand_tracker = None
        try:
            state["message"] = "Loading pose model"
            state["detail"] = "First startup may take a little longer"
            estimator = YOLOSkeletonEstimator()
            state["message"] = "Loading hand tracking"
            state["detail"] = "Preparing video analysis"
            hand_tracker = MediaPipeHandTracker(static_images=True)
            visualizer = SkeletonVisualizer()
            reporter = ReportGenerator()
            state["message"] = "Preparing video analysis"
            session = analyze_session(
                video_paths,
                estimator,
                hand_tracker,
                visualizer,
                analyze_frame,
                reporter,
                interval_seconds=interval_seconds,
                progress_callback=update_progress,
            )
            return session, reporter
        finally:
            if estimator is not None:
                estimator.release()
            if hand_tracker is not None:
                hand_tracker.release()

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(analyze_in_background)
            while not future.done():
                show_progress(state["message"], state["detail"])
                cv2.waitKey(40)
            session, reporter = future.result()
    except (ValueError, OSError) as error:
        print(f"[ERROR] {error}")
        return
    cv2.destroyWindow("Ergonomics Analysis - Progress")
    finish_assessment(session, reporter)



def main() -> None:
    mode = choose_input_mode()
    if mode is None:
        print("[INFO] No analysis mode was selected.")
        return

    settings = _setup_screen("Choose snapshot interval", [
        ("Seconds between snapshots (any positive number, e.g. 1, 4, 20 or 0.5)", lambda v:v>0)
    ])
    if settings is None:
        return
    interval_seconds=settings[0]
    if mode == "video":
        path=choose_video_file()
        if path is None:
            return
        video_path={"single":path}
        try:
            run_video_file(video_path, interval_seconds)
        finally:
            cv2.destroyAllWindows()
        print("[INFO] Analysis finished.")
        return

    estimator = None
    hand_tracker = None

    try:
        show_progress("Loading pose model", "First startup can take a little longer")
        estimator = YOLOSkeletonEstimator()
        show_progress("Loading hand tracking", "Preparing the selected analysis mode")
        hand_tracker = MediaPipeHandTracker(static_images=(mode == "video"))
        visualizer = SkeletonVisualizer()
        reporter = ReportGenerator()
        if mode == "live":
            run_live_camera(
                estimator,
                hand_tracker,
                visualizer,
                reporter,
                interval_seconds,
            )
    finally:
        if estimator is not None:
            estimator.release()
        if hand_tracker is not None:
            hand_tracker.release()
        cv2.destroyAllWindows()

    print("[INFO] Analysis finished.")


if __name__ == "__main__":
    main()
