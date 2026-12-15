"""Synthetic microscope scope for smoke-testing the agent without tem_sim."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class FakeFrame:
    data: np.ndarray
    t: float
    exposure: float
    controls: dict
    console: dict
    dx: float


class SyntheticScope:
    def __init__(self, true_diameters_nm: np.ndarray, seed: int = 0, fov_nm: float = 500.0, n: int = 1024):
        self.rng = np.random.default_rng(seed)
        self.true_diameters_nm = np.asarray(true_diameters_nm, dtype=float)
        self.fov_nm = fov_nm
        self.n = n
        self.dx = (fov_nm * 1e-9) / n  # m/pixel
        self.t = 0.0
        self.controls = {
            "mag": 5000.0, "exposure": 0.3, "obj.focus": 0.0,
            "stage.x": 0.0, "stage.y": 0.0, "screen.up": 1.0, "beam.blank": 0.0,
        }
        # place tubes in a large world
        self.world_nm = 4000.0
        self.tubes = self._make_tubes()

    def _make_tubes(self):
        tubes = []
        W = self.world_nm
        for d in self.true_diameters_nm:
            # random segment
            cx = self.rng.uniform(-W/2, W/2)
            cy = self.rng.uniform(-W/2, W/2)
            ang = self.rng.uniform(0, math.pi)
            length = float(self.rng.uniform(80, min(1200, W*0.6)))
            tubes.append({"cx": cx, "cy": cy, "ang": ang, "length": length, "diameter": float(d)})
        # add some clumps/noise particles
        for _ in range(30):
            tubes.append({
                "cx": self.rng.uniform(-W/2, W/2), "cy": self.rng.uniform(-W/2, W/2),
                "ang": self.rng.uniform(0, math.pi), "length": float(self.rng.uniform(10, 40)),
                "diameter": float(self.rng.uniform(8, 20)), "clump": True,
            })
        return tubes

    def set(self, key, value=None):
        if isinstance(key, dict):
            self.controls.update(key)
        else:
            self.controls[key] = value

    def get(self, key):
        return self.controls.get(key, 0.0)

    def console(self):
        return {
            "obs.stage_x": self.controls.get("stage.x", 0.0),
            "obs.stage_y": self.controls.get("stage.y", 0.0),
            "obs.stage_moving": 0.0,
        }

    def wait(self, seconds, dt=0.1):
        self.t += float(seconds)

    def move_to(self, x, y, dt=0.5, timeout=600.0):
        # simulate travel time
        dx = x - self.controls.get("stage.x", 0.0)
        dy = y - self.controls.get("stage.y", 0.0)
        dist = math.hypot(dx, dy)
        self.t += max(0.05, dist / 100e-6)  # 100 um/s
        self.controls["stage.x"] = x
        self.controls["stage.y"] = y
        return self.console()

    def acquire(self, exposure=None):
        if exposure is not None:
            self.controls["exposure"] = exposure
        exp = float(self.controls.get("exposure", 0.3))
        # update FOV based on mag (rough: 5000 mag -> 2000nm, 60000 -> 170nm)
        mag = float(self.controls.get("mag", 5000.0))
        # simple model: fov_nm scales inversely with mag
        base = 1000.0 * (5000.0 / max(mag, 1.0)) * 2.0
        fov_nm = max(50.0, min(8000.0, base))
        self.dx = (fov_nm * 1e-9) / self.n
        self.t += exp
        img = self._render(fov_nm)
        return FakeFrame(
            data=img, t=self.t, exposure=exp,
            controls=dict(self.controls), console=self.console(), dx=self.dx,
        )

    def _render(self, fov_nm: float):
        n = self.n
        img = np.full((n, n), 0.82, dtype=np.float32)
        # noise
        img += self.rng.normal(0, 0.015, img.shape).astype(np.float32)
        cx_w = self.controls.get("stage.x", 0.0) * 1e9  # m -> nm
        cy_w = self.controls.get("stage.y", 0.0) * 1e9
        scale = n / fov_nm  # px per nm
        # defocus blur
        defocus_nm = abs(float(self.controls.get("obj.focus", 0.0)) * 1e9)
        blur_sigma = 0.5 + 0.01 * defocus_nm  # simplistic

        tube_layer = np.zeros((n, n), dtype=np.float32)
        for t in self.tubes:
            # tube center in image coords
            dx = t["cx"] - cx_w
            dy = t["cy"] - cy_w
            # quick reject
            if abs(dx) > fov_nm and abs(dy) > fov_nm:
                continue
            length = t["length"]
            ang = t["ang"]
            x0 = (dx - math.cos(ang) * length / 2) * scale + n / 2
            y0 = (dy - math.sin(ang) * length / 2) * scale + n / 2
            x1 = (dx + math.cos(ang) * length / 2) * scale + n / 2
            y1 = (dy + math.sin(ang) * length / 2) * scale + n / 2
            thickness = max(1, int(round(t["diameter"] * scale)))
            # dark line for tube walls/body
            intensity = 0.25 if t.get("clump") else 0.18
            cv2.line(tube_layer, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))),
                     intensity, thickness=thickness, lineType=cv2.LINE_AA)
            # for larger tubes draw two edges (hollow look) when resolved
            if not t.get("clump") and t["diameter"] * scale > 5:
                edge_off = max(1, thickness // 2 - 1)
                nx, ny = -math.sin(ang), math.cos(ang)
                for sgn in (-1, 1):
                    ox, oy = nx * edge_off, ny * edge_off
                    cv2.line(tube_layer,
                             (int(round(x0 + ox)), int(round(y0 + oy))),
                             (int(round(x1 + ox)), int(round(y1 + oy))),
                             0.10, thickness=1, lineType=cv2.LINE_AA)

        if blur_sigma > 0.7:
            k = int(blur_sigma * 3) | 1
            k = max(3, min(k, 31))
            tube_layer = cv2.GaussianBlur(tube_layer, (k, k), blur_sigma)

        img = img - tube_layer
        # dose/exposure effect
        exp = float(self.controls.get("exposure", 0.3))
        noise_scale = 0.02 / max(0.1, math.sqrt(exp))
        img += self.rng.normal(0, noise_scale, img.shape).astype(np.float32)
        img = np.clip(img, 0, 1)
        # return as "electrons/pixel" like simulator
        return (img * 1000 * exp).astype(np.float32)
