"""Check pixel-to-nm conversion, rotation and the visible-length convention."""
import numpy as np

from measure import measure


def synthetic_frame(angle, width_nm, length_nm, dx, seed=3):
    y, x = np.indices((192, 192), dtype=float) - 95.5
    a = np.deg2rad(angle)
    across = (y * np.cos(a) - x * np.sin(a)) * dx
    along = (x * np.cos(a) + y * np.sin(a)) * dx
    walls = sum(np.exp(-0.5 * ((across - j * width_nm / 2) / 0.18) ** 2) for j in (-1, 1))
    window = 0.5 + 0.5 * np.tanh((length_nm / 2 - np.abs(along)) / 0.4)
    noise = np.random.default_rng(seed).normal(0, 0.18, x.shape)
    return 40 + noise - 2.0 * walls * window


for angle, width, length in [(0, 1.4, 17), (30, 4.3, 21), (65, 8.0, 35)]:
    dx = 0.15
    results = measure(synthetic_frame(angle, width, length, dx), dx)
    assert results, (angle, width)
    best = results[0]
    assert abs(best.diameter_nm - width) < 0.45, best
    assert abs(best.visible_length_nm - length) < 4.5 or best.length_censored, best
    print(f"{angle:2}°: diameter {best.diameter_nm:.2f} nm; visible length {best.visible_length_nm:.1f} nm"
          f" ({'censored' if best.length_censored else 'interior'})")

assert not measure(np.full((64, 64), 100.0), 0.15)
