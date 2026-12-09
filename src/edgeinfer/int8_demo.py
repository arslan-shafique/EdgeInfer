"""Small symmetric INT8 example for understanding scale and rounding."""

import numpy as np


def symmetric_int8(values: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Use one scale for the vector and a zero point of zero."""
    largest = float(np.max(np.abs(values)))
    scale = largest / 127 if largest else 1.0
    integers = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    return scale, integers, integers.astype(np.float64) * scale


if __name__ == "__main__":
    values = np.array([-1.0, -0.3, 0.0, 0.4, 1.0])
    scale, integers, reconstructed = symmetric_int8(values)
    error = np.abs(values - reconstructed)
    print("Scale:", scale)
    print("INT8 values:", integers.tolist())
    print("Reconstructed:", reconstructed.round(6).tolist())
    print("Maximum absolute error:", float(error.max()))
    print("Mean absolute error:", float(error.mean()))
