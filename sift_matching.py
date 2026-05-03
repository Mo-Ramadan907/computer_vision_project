import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional


MATCH_THRESHOLD = 15


@dataclass
class SiftResult:
    match_image: np.ndarray
    total_matches: int
    good_matches: int
    object_found: bool
    message: str


def detect_and_match(image_a: np.ndarray, image_b: np.ndarray, ratio: float = 0.75) -> SiftResult:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(kp_a) < 2 or len(kp_b) < 2:
        blank = _draw_no_match(image_a, image_b)
        return SiftResult(
            match_image=blank,
            total_matches=0,
            good_matches=0,
            object_found=False,
            message="Not enough keypoints found in one or both images.",
        )

    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    try:
        matches = flann.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des_a, des_b, k=2)

    good = [m for m, n in matches if m.distance < ratio * n.distance]

    result_img = cv2.drawMatchesKnn(
        image_a,
        kp_a,
        image_b,
        kp_b,
        [[m] for m in good],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchColor=(0, 220, 100),
        singlePointColor=(100, 100, 100),
    )

    found = len(good) >= MATCH_THRESHOLD
    msg = (
        f"Object recognized - {len(good)} strong matches found."
        if found
        else f"Object not recognized - only {len(good)} matches (need {MATCH_THRESHOLD}+)."
    )

    return SiftResult(
        match_image=result_img,
        total_matches=len(matches),
        good_matches=len(good),
        object_found=found,
        message=msg,
    )


def _draw_no_match(image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
    h = max(image_a.shape[0], image_b.shape[0])
    combined = np.zeros((h, image_a.shape[1] + image_b.shape[1], 3), dtype=np.uint8)
    combined[: image_a.shape[0], : image_a.shape[1]] = image_a
    combined[: image_b.shape[0], image_a.shape[1] :] = image_b
    return combined
