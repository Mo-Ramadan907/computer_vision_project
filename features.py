import cv2
import numpy as np
from skimage.feature import hog


def extract_hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    features = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        feature_vector=True,
        block_norm="L2-Hys",
    )
    return features.astype(np.float32)


def extract_hsv_histogram(image, bins=(8, 8, 8)):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        bins,
        [0, 180, 0, 256, 0, 256],
    )
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def extract_sift_bow(image, bow_extractor, detector=None):
    if detector is None:
        detector = cv2.SIFT_create()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    keypoints = detector.detect(gray)

    if not keypoints:
        vocab_size = bow_extractor.getVocabularySize()
        return np.zeros(vocab_size, dtype=np.float32)

    descriptor = bow_extractor.compute(gray, keypoints)
    return descriptor.flatten().astype(np.float32)


def build_sift_vocabulary(images, vocab_size=64):
    sift = cv2.SIFT_create()
    bow_trainer = cv2.BOWKMeansTrainer(vocab_size)

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        _, descriptors = sift.detectAndCompute(gray, None)
        if descriptors is not None:
            bow_trainer.add(descriptors)

    vocabulary = bow_trainer.cluster()

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    bow_extractor = cv2.BOWImgDescriptorExtractor(sift, matcher)
    bow_extractor.setVocabulary(vocabulary)

    return vocabulary, bow_extractor


def extract_features(image, use_sift=False, bow_extractor=None):
    hog_feat = extract_hog(image)
    hsv_feat = extract_hsv_histogram(image)

    parts = [hog_feat, hsv_feat]

    if use_sift and bow_extractor is not None:
        sift_feat = extract_sift_bow(image, bow_extractor)
        parts.append(sift_feat)

    return np.concatenate(parts)


def feature_dim_info(image_size=(64, 64), use_sift=False, vocab_size=64, bins=(8, 8, 8)):
    h, w = image_size
    hog_cells_h = h // 8
    hog_cells_w = w // 8
    blocks_h = hog_cells_h - 1
    blocks_w = hog_cells_w - 1
    hog_dim = blocks_h * blocks_w * 4 * 9
    hsv_dim = bins[0] * bins[1] * bins[2]
    sift_dim = vocab_size if use_sift else 0
    total = hog_dim + hsv_dim + sift_dim
    print(f"HOG: {hog_dim} | HSV: {hsv_dim} | SIFT: {sift_dim} | Total: {total}")
    return total
