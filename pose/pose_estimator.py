"""Deep-learning skeletal pose estimator with synthesized neck landmark and excluded facial peripherals (eyes and ears)."""

from typing import Dict, List, Optional
import numpy as np
from ultralytics import YOLO

from pose.keypoint_schema import KeypointData
import config


class YOLOSkeletonEstimator:
    """Extracts human skeletal keypoints, synthesizes neck, and removes eyes and ears."""

    def __init__(self, model_path: str = "yolov8n-pose.pt") -> None:
        """Load YOLOv8-Pose model."""
        self.model = YOLO(model_path)
        # 1, 2 (Eyes) and 3, 4 (Ears) completely removed; 17 added as Neck
        self.keypoint_names = {
        0: "Nose",
        3: "L_Ear",
        4: "R_Ear",
        5: "L_Shoulder",
        6: "R_Shoulder",
        7: "L_Elbow",
        8: "R_Elbow",
        9: "L_Wrist",
        10: "R_Wrist",
        11: "L_Hip",
        12: "R_Hip",
        13: "L_Knee",
        14: "R_Knee",
        15: "L_Ankle",
        16: "R_Ankle",
    17: "Neck",
}

    def _make_keypoints(self, coords, confs) -> Optional[Dict[int, KeypointData]]:
        """Convert one detected person to normalized application keypoints."""
        if np.mean(confs) < 0.25:
            return None

        keypoints: Dict[int, KeypointData] = {}
        for idx in range(len(coords)):
            if idx in (1, 2):
                continue
            name = self.keypoint_names.get(idx, f"P_{idx}")
            keypoints[idx] = KeypointData(
                id=idx,
                name=name,
                x=float(coords[idx][0]),
                y=float(coords[idx][1]),
                z=0.0,
                visibility=float(confs[idx]),
            )

        l_sho_conf = float(confs[5])
        r_sho_conf = float(confs[6])
        if l_sho_conf > 0.25 and r_sho_conf > 0.25:
            neck_x = float((coords[5][0] + coords[6][0]) / 2.0)
            neck_y = float((coords[5][1] + coords[6][1]) / 2.0)
            neck_conf = float((l_sho_conf + r_sho_conf) / 2.0)
        elif l_sho_conf > 0.25:
            neck_x, neck_y, neck_conf = float(coords[5][0]), float(coords[5][1]), l_sho_conf
        elif r_sho_conf > 0.25:
            neck_x, neck_y, neck_conf = float(coords[6][0]), float(coords[6][1]), r_sho_conf
        else:
            neck_x, neck_y, neck_conf = 0.0, 0.0, 0.0

        if neck_conf > 0.25:
            keypoints[17] = KeypointData(
                id=17,
                name="Neck",
                x=neck_x,
                y=neck_y,
                z=0.0,
                visibility=neck_conf,
            )
        return keypoints

    def estimate_all(self, frame_bgr: np.ndarray) -> List[Dict[int, KeypointData]]:
        """Run pose inference and return every confidently detected person."""
        results = self.model(frame_bgr, verbose=False)
        if not results or len(results[0].keypoints) == 0:
            return []

        kpts_obj = results[0].keypoints
        coords_all = kpts_obj.xyn.cpu().numpy()
        confs_all = (
            kpts_obj.conf.cpu().numpy()
            if kpts_obj.conf is not None
            else np.ones(coords_all.shape[:2], dtype=np.float32)
        )
        people = []
        for coords, confs in zip(coords_all, confs_all):
            person = self._make_keypoints(coords, confs)
            if person is not None:
                people.append(person)
        return people

    def estimate(self, frame_bgr: np.ndarray) -> Optional[Dict[int, KeypointData]]:
        """Run pose inference and return the highest-ranked detected person."""
        people = self.estimate_all(frame_bgr)
        return people[0] if people else None

    def release(self) -> None:
        """Release allocated resources."""
        pass
