import cv2
import numpy as np


def apply_gaussian(image, kernel_size=5, sigma=1.0):
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def apply_median(image, kernel_size=5):
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.medianBlur(image, kernel_size)


def preprocess(image, method="gaussian", kernel_size=5, sigma=1.0):
    if method == "gaussian":
        return apply_gaussian(image, kernel_size, sigma)
    elif method == "median":
        return apply_median(image, kernel_size)
    elif method is None or method == "none":
        return image.copy()
    else:
        raise ValueError(f"Unknown filter method: {method}. Choose 'gaussian', 'median', or None.")


def resize_and_pad(image, target_size=(64, 64)):
    h, w = image.shape[:2]
    scale = min(target_size[0] / h, target_size[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((target_size[0], target_size[1], image.shape[2] if image.ndim == 3 else 1),
                      dtype=image.dtype)
    y_off = (target_size[0] - new_h) // 2
    x_off = (target_size[1] - new_w) // 2

    if image.ndim == 3:
        padded[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    else:
        padded[y_off:y_off+new_h, x_off:x_off+new_w, 0] = resized

    return padded if image.ndim == 3 else padded[:, :, 0]


def normalize_brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def prepare_crop(image, filter_method="gaussian", target_size=(64, 64), normalize=True):
    img = preprocess(image, method=filter_method)
    if normalize:
        img = normalize_brightness(img)
    img = resize_and_pad(img, target_size)
    return img
