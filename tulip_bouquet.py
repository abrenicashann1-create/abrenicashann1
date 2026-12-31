from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import pygame
    PYGAME_AVAILABLE = True
    PYGAME_ERROR = ""
except Exception as exc:
    pygame = None  # type: ignore[assignment]
    PYGAME_AVAILABLE = False
    PYGAME_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False


WIDTH, HEIGHT = 1080, 1920
LIVE_SCALE = 0.5
BACKGROUND = (5, 5, 5)
SEED = 7

TULIPS = ((0.05, -1.05), (-1.00, -0.85), (0.98, -0.72), (-1.60, -0.15), (1.55, -0.15), (-0.52, -0.20),
          (0.55, -0.15), (-1.12, 0.62), (1.08, 0.66), (0.08, 0.62), (-0.45, 1.25), (0.62, 1.30))
TULIP_HEIGHT = 1.24
TULIP_WIDTH = 1.16
DEW_PER_PETAL = 3
LEAF_COUNT = 20
SPRAY_COUNT = 40
BLOSSOMS_PER_SPRAY = 11

TURN_ANGLE = -22.77
SWAY = 0.05
LEAN = 4.570
BREATH = 0.22
CAMERA_TILT = 20.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.55

# Animation settings (seamless loop over LOOP_SECONDS)
LOOP_SECONDS = 8.0
ORBIT_ANGLE = 11.0
TILT_SWING = 2.4
SWAY_BOOST = 2.6
BREATH_AMP = 0.34
SUN_SWEEP = 0.65
TOKEN_SHIMMER_SPEED = 2.0
DEW_PULSE = 0.25

SUN_SHADOW = 0.30
SUN_SHIFT = -0.891
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.30

PETAL_COUNT = 30
PETAL_SIZE = (0.17, 0.30)

CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.72
OUTLINE = 0.48
OCCLUSION = 0.56
TRANSLUCENCY = 0.52

# Flower palette from uploaded swatch: #48235C, #6E3481, #A569BD, #E8DDF0, #F6ECFA
PETAL_DEEP = (110, 52, 129)     # #6E3481 rich amethyst
PETAL_SHADOW = (72, 35, 92)     # #48235C deep royal plum
PETAL_PINK = (165, 105, 189)    # #A569BD luminous orchid lavender
PETAL_PALE = (232, 221, 240)    # #E8DDF0 soft mist lilac
PETAL_BASE = (246, 236, 250)    # #F6ECFA pearl lavender
STEM_COLOR = (108, 138, 82)
LEAF_LIGHT, LEAF_DARK = (116, 148, 86), (26, 52, 34)
TWIG_COLOR = (112, 130, 78)
BLOSSOM_COLORS = ((246, 236, 250), (232, 221, 240), (165, 105, 189), (186, 194, 152))
PAPER_LIGHT, PAPER_DARK = (244, 232, 226), (138, 114, 116)
RIBBON_LIGHT, RIBBON_DARK = (214, 178, 232), (110, 52, 129)
SUN_COLOR, SHADE_COLOR = (246, 234, 252), (192, 162, 214)
DUST_COLOR = (232, 221, 240)
RAY_COLOR = (188, 138, 216)
ANTHER_COLOR, PISTIL_COLOR = (72, 35, 92), (232, 221, 240)

HUD_SIZE = 25
HUD_MARGIN = 56
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"
WIN_FONT_PATHS_BOLD = (
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
)
WIN_FONT_PATHS_REG = (
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
)

EMPTY_M, TULIP_M, STEM_M, LEAF_M, BLOSSOM_M, PAPER_M, RIBBON_M, PETAL_M = range(8)
TOKENS = (
    (" ", " ", " "),
    ("(;)", "tulip()", "tulip{}bloom()"),
    ("|;", "stem|", "stem()"),
    (";,", "leaf;", "leaf()"),
    ("*", "*o", "@*"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("~", "petal", "petal"),
)

TAU = math.tau
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.62, 0.55, 0.56]) / np.linalg.norm([-0.62, 0.55, 0.56])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def dome_height(x: float, z: float) -> float:
    return 1.55 - 0.24 * x * x - 0.62 * z


class Bouquet:
    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        self.grain = np.random.default_rng(SEED + 2)
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.kinds: list[int] = []
        self._paper()
        self._ribbon()
        for x, z in TULIPS:
            self._tulip(np.array([x, dome_height(x, z), z]))
        for k in range(LEAF_COUNT):
            self._leaf(k)
        for k in range(SPRAY_COUNT):
            self._spray(k)
        fields = (np.concatenate(f) for f in zip(*self.parts))
        self.offset, self.local, self.opening, self.nrm, self.nrm_open, self.color, self.material, self.item = fields
        self.kind = np.array(self.kinds)
        self.angle = self.rng.uniform(0, TAU, len(self.kind)).astype(np.float32)
        self.item_phase = self.rng.uniform(0, TAU, len(self.kind)).astype(np.float32)
        self.base_open = (1.0 - BREATH * (0.5 - 0.5 * np.cos(LEAN + self.angle * 0.3))).astype(np.float32)
        self.open = self.base_open.copy()
        self.lean = (SWAY * np.stack([np.sin(2 * LEAN + self.angle), 0 * self.angle,
                                      np.cos(LEAN + self.angle)], axis=1)).astype(np.float32)
        self.bend = np.where(np.isin(self.material, (TULIP_M, STEM_M, LEAF_M, BLOSSOM_M)),
                             np.clip(self.offset[:, 1] / 4.0, 0, 1.3) ** 2, 0.0).astype(np.float32)
        # Subtle secondary flutter weight for the hanging ribbon tails
        self.ribbon_flutter = np.where(
            (self.material == RIBBON_M) & (self.local[:, 1] < -0.15),
            np.clip((-self.local[:, 1] - 0.15) / 1.9, 0.0, 1.0) ** 1.6,
            0.0,
        ).astype(np.float32)
        self.dew_mask = (self.material == TULIP_M) & (self.color.min(axis=1) > 225)
        self.static_base = (KNOT.astype(np.float32) + self.offset + self.local).astype(np.float32)
        self.nrm_delta = (self.nrm_open - self.nrm).astype(np.float32)

    def _item(self, kind: int) -> None:
        self.kinds.append(kind)

    def _add(self, offset, local, nrm, color, material, opened=None, nrm_open=None, keep=None):
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        n = len(nrm)
        full = [np.broadcast_to((np.zeros(3) + a).reshape(-1, 3).astype(np.float32), (n, 3)) for a in (offset, local, color)]
        opening = full[1] * 0 if opened is None else np.asarray(opened, np.float32).reshape(-1, 3) - full[1]
        nrm_open = nrm if nrm_open is None else np.asarray(nrm_open, np.float32).reshape(-1, 3)
        part = (full[0], full[1], opening, nrm, nrm_open, full[2], np.full(n, material, np.int8),
                np.full(n, len(self.kinds) - 1))
        self.parts.append(part if keep is None else tuple(f[keep.ravel()] for f in part))

    def _paper(self) -> None:
        self._item(PAPER_M)
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            a = np.linspace(-math.pi, math.pi, int(TAU * 2.6 / self.spacing), endpoint=False)[None]
            s = np.linspace(0, 1, int(5.8 / self.spacing))[:, None]
            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
            limit = 0.35 + 0.50 * smoothstep(0.0, 0.55, side) + 0.10 * smoothstep(0.5, 1.0, side)
            q = s * (limit + 0.12 * wedge * smoothstep(0.05, 0.3, side) - 0.05 * layer)
            fold = np.sin(a * 9 + 1.4 * layer) + 0.5 * np.sin(a * 16 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))
            r = 0.30 + 2.35 * q ** 0.80 + 0.10 * layer * smoothstep(0.1, 0.5, q) + 0.14 * lip
            r = r + 0.055 * fold * smoothstep(0.0, 0.2, q) * (1 - 0.6 * q)
            y = 5.0 * q - 0.16 * lip ** 2
            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            tone = 0.66 + 0.16 * fold * (1 - 0.6 * q) + 0.10 * s - 0.35 * np.exp(-(q / 0.07) ** 2)
            color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
            color = mix(color, rgb((255, 244, 216)), 0.8 * smoothstep(0.975, 0.99, s))
            hidden = (layer == 1) & (side > 0.62) & (s < 0.80) & np.ones(y.shape, bool)
            self._add(grid, 0, sheet_normals(grid), color, PAPER_M, keep=~hidden)
        a = np.linspace(0, TAU, int(TAU * 1.4 / self.spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(2.5 / self.spacing))[:, None]
        fold = np.sin(a * 7) + 0.5 * np.sin(a * 12 + 1.0)
        r = (0.30 + 0.72 * np.sin(math.pi / 2 * s ** 0.8)) * (1 + 0.10 * fold * (1 - 0.4 * s))
        grid = surface_grid(r * np.sin(a), -1.75 * s + 0.05 * fold * s, r * np.cos(a))
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(0.55 + 0.26 * fold + 0.15 * s, 0, 1))
        self._add(grid, 0, sheet_normals(grid), color, PAPER_M, keep=(np.cos(a) > -0.55) & (s >= 0))

    def _ribbon(self) -> None:
        self._item(RIBBON_M)
        a = np.linspace(0, TAU, int(TAU * 0.5 / self.spacing), endpoint=False)[None]
        h = np.linspace(-1, 1, max(6, int(0.30 / self.spacing)))[:, None]
        band = surface_grid(0.40 * np.sin(a), 0.13 * h * np.ones_like(a), 0.40 * np.cos(a))
        tone = 0.6 + 0.3 * np.cos(h * 7) * np.ones_like(a)
        self._add(0, band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
        front = np.array([0.0, 0.02, 0.46])
        for sign in (-1, 1):
            loop = bezier([(0, 0, 0), (sign * 1.25, 0.95, 0.20), (sign * 1.75, -0.70, 0.34), (0, 0, 0.10)], 80)
            tail = bezier([(0, 0, 0.05), (sign * 0.35, -0.50, 0.42), (sign * 0.50, -1.15, 0.75),
                           (sign * 1.05, -2.05, 0.80)], 60)
            for path, width in ((loop, 0.14), (tail, 0.15)):
                n = int(path_length(path) / self.spacing * 1.2)
                t = np.linspace(0, 1, n)
                center = resample(path, n)
                flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
                across = normalize(0.8 * flat + [0.0, 0.0, 0.5])
                v = np.linspace(-1, 1, max(7, int(2 * width / self.spacing * 1.2)))
                w = width * (0.35 + 0.65 * smoothstep(0, 0.2, t))
                grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
                tone = np.clip(0.55 + 0.35 * np.sin(9 * t + sign)[:, None] + 0.25 * np.abs(v)[None] ** 4, 0, 1)
                self._add(0, grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
        ball = normalize(self.grain.normal(0, 1, (900, 3)))
        self._add(0, front + (0, 0, 0.08) + ball * (0.15, 0.14, 0.10), ball, RIBBON_LIGHT, RIBBON_M)

    def _stem(self, end: np.ndarray, radius: float, color, material: int) -> np.ndarray:
        end = end - KNOT
        path = bezier([(0, 0, 0), end * (0.15, 0.35, 0.15), end * (0.75, 0.68, 0.75), end], 40)
        pos, nrm = tube(path, radius, self.spacing)
        self._add(pos, 0, nrm, color, material)
        return path

    def _tulip(self, base: np.ndarray) -> None:
        self._item(TULIP_M)
        rng = self.rng
        size, deep, loose = rng.uniform(0.88, 1.10), rng.uniform(0.0, 0.55), rng.uniform(0.35, 1.0)
        path = self._stem(base, 0.055, STEM_COLOR, STEM_M)
        axis = normalize(normalize(path[-1] - path[-6]) + rng.uniform(-0.20, 0.20, 3) + (0, 0, 0.12))
        frame = flower_frame(axis, rng.uniform(0, TAU))
        knots = np.array((0.0, 0.14, 0.42, 0.75, 1.0))
        closed = np.array((0.04, 0.25, 0.35, 0.27, 0.08))
        opened = closed + loose * (np.array((0.04, 0.29, 0.43, 0.41, 0.35)) - closed)
        s = np.linspace(0, 1, int(1.25 * TULIP_HEIGHT / self.spacing))[:, None]
        u = np.linspace(-1, 1, int(1.15 / self.spacing))[None]
        outline = np.sin(math.pi * (0.15 + 0.62 * s)) ** 0.65 * (1 - s ** 6) ** 0.55
        for petal in range(6):
            outer = petal % 2 == 0
            turn, tall, lean, wave = rng.uniform(-0.10, 0.10), rng.uniform(0.93, 1.06), rng.uniform(-0.03, 0.05), rng.uniform(0, TAU)
            angle = TAU * petal / 6 + turn + math.radians(62) * outline * u
            grids = []
            for profile, flare in ((closed, 0.0), (opened, loose)):
                r = np.polyval(np.polyfit(knots, profile, 4), s) * TULIP_WIDTH
                r = r * ((1.07 if outer else 0.90) + 0.060 * u - 0.07 * u ** 2)
                r = r + lean * flare * s ** 2 + 0.020 * np.exp(-(u / 0.10) ** 2) * np.sin(math.pi * s)
                r = r + 0.010 * np.cos(u * 11) * np.sin(math.pi * s)
                r = r + (0.012 * np.sin(5 * u + wave) * np.abs(u) + 0.05 * flare * (1 - u ** 2)) * s ** 5
                height = TULIP_HEIGHT * tall * s * (1.0 if outer else 1.04) - 0.035 * flare * s ** 6
                grids.append(surface_grid(r * np.cos(angle), height, r * np.sin(angle)) * size @ frame)
            border = 0.70 + 0.07 * np.sin(17 * s + wave) + 0.05 * np.sin(31 * s + 2 * wave * np.sign(u)) - 0.30 * smoothstep(0.55, 1.0, s)
            flame = smoothstep(border + 0.20, border - 0.22, np.abs(u))
            color = mix(rgb(PETAL_PALE), rgb(PETAL_PINK), flame * (0.55 + 0.45 * smoothstep(1.0, 0.6, s)))
            heart = np.exp(-(u / (0.48 - 0.22 * s)) ** 2) * smoothstep(0.98, 0.40, s)
            color = mix(color, rgb(PETAL_SHADOW), np.clip(0.55 * heart, 0, 1))
            color = mix(color, rgb(PETAL_DEEP), np.clip(0.45 * heart + deep * 0.45 * flame, 0, 1))
            vein = (0.5 + 0.5 * np.cos(u * 14 * (1 - 0.2 * s) + 0.5 * np.sin(5 * s + wave))) ** 3
            color = mix(color, rgb(PETAL_SHADOW), 0.36 * vein * flame)
            color = mix(color, rgb(PETAL_PALE), 0.38 * np.exp(-(u / 0.07) ** 2) * smoothstep(0.95, 0.5, s) * smoothstep(0.1, 0.3, s))
            color = mix(color, rgb(PETAL_BASE), 0.85 * smoothstep(0.24, 0.02, s) * np.ones_like(u))
            if not outer:
                color = color * (0.92 - 0.34 * smoothstep(0.35, 0.95, np.abs(u)) * smoothstep(0.98, 0.70, s))[..., None]
            for _ in range(DEW_PER_PETAL if outer else 0):
                ds = (s - rng.uniform(0.25, 0.85)) * TULIP_HEIGHT
                du = (u - rng.uniform(-0.7, 0.7)) * 0.42
                drop = rng.uniform(0.026, 0.040)
                color = color * (1.0 - 0.30 * np.exp(-((ds + 0.9 * drop) ** 2 + du ** 2) / drop ** 2))[..., None]
                color = mix(color, rgb((255, 255, 255)), 0.92 * np.exp(-(ds ** 2 + du ** 2) / (0.75 * drop) ** 2))
            self._add(path[-1], grids[0], sheet_normals(grids[0]), color, TULIP_M, grids[1], sheet_normals(grids[1]))
        for j in range(7):
            out = np.array([math.cos(TAU * j / 6), 0.0, math.sin(TAU * j / 6)]) * (0.0 if j == 6 else 0.13)
            tall = 0.46 if j == 6 else 0.50
            line = np.array([out * 0.4, out + (0, tall * 0.5, 0), out * 1.15 + (0, tall, 0)]) * size @ frame
            pos, nrm = tube(line, (0.05, 0.05, 0.07) if j == 6 else (0.014, 0.018, 0.036), self.spacing)
            tint = np.where(np.linspace(0, 1, len(pos))[:, None, None] > 0.45, rgb(ANTHER_COLOR), rgb(PISTIL_COLOR))
            tint = rgb(PISTIL_COLOR) if j == 6 else tint
            self._add(path[-1], pos, nrm, np.broadcast_to(tint, pos.shape), STEM_M)

    def _leaf(self, k: int) -> None:
        rng = self.rng
        azimuth = TAU * k * 0.618
        reach = rng.uniform(0.7, 1.75)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * 0.8
        end = np.array([x, dome_height(x, z) - rng.uniform(0.0, 0.55), z]) - KNOT
        self._item(LEAF_M)
        path = resample(bezier([(0, 0, 0), end * (0.2, 0.35, 0.2), end * (0.6, 0.75, 0.6), end], 60),
                        int(5.0 / self.spacing))
        t = np.linspace(0, 1, len(path))[:, None]
        v = np.linspace(-1, 1, int(0.55 / self.spacing))[None]
        out = normalize(np.array([x, 0.0, z]) + 1e-6)
        side = normalize(np.cross([0.0, 1.0, 0.0], out) + rng.uniform(-0.5, 0.5) * out)
        width = rng.uniform(0.17, 0.25) * np.sin(math.pi * np.clip(t, 0.0, 1.0) ** 1.5) ** 0.8
        grid = path[:, None] + side * (width * v)[..., None] + out * (0.10 * v ** 2 * np.ones_like(t))[..., None]
        tone = np.clip(0.20 + 0.60 * t - 0.30 * np.exp(-(v / 0.16) ** 2) + 0.12 * np.cos(v * 16), 0, 1)
        self._add(grid, 0, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)

    def _spray(self, k: int) -> None:
        rng = self.rng
        azimuth, reach = TAU * k * 0.618, 1.85 * math.sqrt((k + 0.5) / SPRAY_COUNT)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * (0.55 if math.cos(azimuth) > 0 else 0.85)
        x *= 0.82 if z > 0 else 1.0
        lift = 0.75 + 0.35 * rng.random() if z < -0.3 else 0.30 * rng.random() + 0.42
        end = np.array([x, dome_height(x, z) + lift, z])
        self._item(BLOSSOM_M)
        path = self._stem(end, 0.014, TWIG_COLOR, STEM_M)
        color = rgb(BLOSSOM_COLORS[rng.integers(len(BLOSSOM_COLORS))])
        ball = normalize(self.grain.normal(0, 1, (max(30, int(0.10 / self.spacing ** 2)), 3)))
        for _ in range(BLOSSOMS_PER_SPRAY):
            root = path[int(len(path) * rng.uniform(0.80, 0.99))]
            end = root + normalize(rng.normal(0, 1, 3) + (0, 0.9, 0)) * rng.uniform(0.16, 0.44)
            twig = root + (end - root) * np.linspace(0, 1, max(4, int(0.5 / self.spacing)))[:, None]
            self._add(twig, 0, np.broadcast_to([0.0, 0.5, 0.8], twig.shape), rgb(TWIG_COLOR) * 0.9, STEM_M)
            self._add(end, ball * rng.uniform(0.032, 0.054), ball, color * rng.uniform(0.85, 1.05), BLOSSOM_M)

    def positions(self, phase: float = 0.0, animate: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if animate:
            # 1) Breathing / Blooming tulips (staggered per tulip)
            breath_wave = 0.5 - 0.5 * np.cos(phase + self.item_phase)
            self.open = np.clip(self.base_open - BREATH_AMP * (breath_wave - 0.35), 0.18, 1.0).astype(np.float32)
            # 2) Gentle layered wind sway
            gust_x = math.sin(phase) + 0.35 * math.sin(2.0 * phase + 0.9)
            gust_z = math.cos(phase + 0.4) + 0.25 * math.sin(2.0 * phase - 0.5)
            lean_dir_x = np.sin(2 * LEAN + self.angle + 0.28 * np.sin(phase + self.item_phase))
            lean_dir_z = np.cos(LEAN + self.angle + 0.22 * np.cos(phase + self.item_phase))
            lean = (SWAY * SWAY_BOOST * np.stack([
                lean_dir_x * (0.55 + 0.45 * gust_x) + 0.45 * gust_x,
                np.zeros_like(self.angle),
                lean_dir_z * (0.55 + 0.45 * gust_z) + 0.35 * gust_z,
            ], axis=1)).astype(np.float32)
        else:
            self.open = self.base_open
            lean = self.lean

        opened = self.open[self.item][:, None]
        pos = self.static_base + self.opening * opened + lean[self.item] * self.bend[:, None]
        if animate:
            # Subtle flutter on hanging ribbon tails
            pos[:, 0] += self.ribbon_flutter * np.float32(0.085 * math.sin(2.0 * phase + 0.6))
            pos[:, 2] += self.ribbon_flutter * np.float32(0.055 * math.cos(phase + 0.3))
        return pos, opened


class Petals:
    ROWS, COLS = 13, 10

    def __init__(self):
        rng = np.random.default_rng(SEED + 3)
        n = PETAL_COUNT
        s, u = np.linspace(0, 1, self.ROWS)[:, None], np.linspace(-1, 1, self.COLS)[None]
        width = 0.40 * np.sin(math.pi * (0.10 + 0.82 * s)) ** 0.7
        grid = surface_grid(width * u, 0.16 * u ** 2 + 0.22 * (s - 0.5) ** 2, s - 0.5)
        self.shape = grid.reshape(-1, 3).astype(np.float32)
        self.normal = sheet_normals(grid).reshape(-1, 3).astype(np.float32)
        tone = mix(rgb(PETAL_BASE), rgb(PETAL_PINK), smoothstep(0.0, 0.35, s) * np.ones_like(u))
        tone = mix(tone, rgb(PETAL_PALE), 0.7 * np.abs(u) ** 2 * np.ones_like(s)).reshape(-1, 3)
        self.color = (tone[None] * rng.uniform(0.82, 1.05, (n, 1, 1))).reshape(-1, 3).astype(np.float32)
        self.size = rng.uniform(*PETAL_SIZE, n)
        self.axis = normalize(rng.normal(0, 1, (n, 3)))
        self.angle = rng.uniform(0, TAU, n)
        self.level = (np.arange(n) * 0.618) % 1.0
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        self.home = side * rng.uniform(0.2, 1.0, n) ** 0.6 * VIEW_WIDTH * 0.52
        self.depth = np.where(np.arange(n) % 4 == 0, 2.7, -3.2)
        # Integer cycles per loop for perfectly seamless falling & tumbling
        self.fall_cycles = rng.choice([1.0, 2.0], n, p=[0.7, 0.3])
        self.spin_cycles = rng.choice([-2.0, -1.0, 1.0, 2.0], n)
        self.sway_amp = rng.uniform(0.18, 0.48, n)
        self.sway_phase = rng.uniform(0, TAU, n)

    def points(self, phase: float = 0.0, animate: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if animate:
            turns = phase / TAU
            level = (self.level + turns * self.fall_cycles) % 1.0
            drift_x = self.home + self.sway_amp * np.sin(phase * 1.0 + self.sway_phase)
            angle = self.angle + phase * self.spin_cycles
        else:
            level, drift_x, angle = self.level, self.home, self.angle
        pos = np.stack([drift_x, 5.7 - 11.6 * level, self.depth], axis=1)
        size = self.size * smoothstep(0.0, 0.03, level) * smoothstep(1.0, 0.97, level)
        size = size * (1.0 - smoothstep(0.2, -0.5, pos[:, 0]) * smoothstep(-4.0, -4.7, pos[:, 1]))
        pick = np.flatnonzero(size > 0.01)
        axis, c, s = self.axis[pick], np.cos(angle[pick])[:, None, None], np.sin(angle[pick])[:, None, None]
        zero = np.zeros(len(pick))
        cross = np.array([[zero, -axis[:, 2], axis[:, 1]], [axis[:, 2], zero, -axis[:, 0]],
                          [-axis[:, 1], axis[:, 0], zero]]).transpose(2, 0, 1)
        spin = np.eye(3) * c + cross * s + axis[:, :, None] * axis[:, None, :] * (1 - c)
        world = (self.shape @ spin.transpose(0, 2, 1)) * size[pick][:, None, None] + pos[pick][:, None]
        normal = self.normal @ spin.transpose(0, 2, 1)
        ids = (pick[:, None] * len(self.shape) + np.arange(len(self.shape))).ravel()
        return ids, world.reshape(-1, 3).astype(np.float32), normal.reshape(-1, 3).astype(np.float32)


class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        self.bouquet = Bouquet(0.97 * cell_w / self.focal * CAMERA_DISTANCE)
        self.petals = Petals()
        self.fixed = len(self.bouquet.item)
        self.color = np.concatenate([self.bouquet.color, self.petals.color])
        self.material = np.concatenate([self.bouquet.material, np.full(len(self.petals.color), PETAL_M, np.int8)])
        self.shine_lut = np.array([0, 0.10, 0.08, 0.12, 0.05, 0.08, 0.40, 0.10], np.float32)
        self.ambient_lut = np.array([0, 0.50, 0.42, 0.36, 0.66, 0.42, 0.50, 0.60], np.float32)
        self.trans_mask = np.isin(self.material, (TULIP_M, PETAL_M, LEAF_M)).astype(np.float32)
        self.dew_full = np.zeros(len(self.color), bool)
        self.dew_full[:self.fixed] = self.bouquet.dew_mask
        self.turn = self.view()

    def _cells(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, depth = self.project(pos)
        col, row = np.floor(x / self.cell_w).astype(np.int64), np.floor(y / self.cell_h).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return np.where(inside, row * self.cols + col, 0), depth, inside

    def _nearest(self, cell: np.ndarray, depth: np.ndarray) -> np.ndarray:
        near = np.full(self.rows * self.cols, np.inf, np.float32)
        np.minimum.at(near, cell, depth)
        return near

    def view(self, yaw_offset: float = 0.0, tilt_offset: float = 0.0) -> np.ndarray:
        yaw = math.radians(TURN_ANGLE + yaw_offset)
        tilt = math.radians(CAMERA_TILT + tilt_offset)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        pitch = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        return (pitch @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)

    def project(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[..., 2]
        scale = self.focal / depth
        return self.cx + scale * pos[..., 0], self.cy - scale * (pos[..., 1] - CENTER_HEIGHT), depth

    def render(self, phase: float = 0.0, animate: bool = True,
               yaw_offset: float = 0.0, tilt_offset: float = 0.0):
        bouquet = self.bouquet
        if animate:
            # 3) Slow camera orbit + optional user parallax
            auto_yaw = ORBIT_ANGLE * math.sin(phase)
            auto_tilt = TILT_SWING * math.sin(phase + 0.7)
            turn = self.view(auto_yaw + yaw_offset, auto_tilt + tilt_offset)
            sun_shift = SUN_SHIFT + SUN_SWEEP * math.sin(phase)
        else:
            turn = self.view(yaw_offset, tilt_offset)
            sun_shift = SUN_SHIFT

        pos, opened = bouquet.positions(phase, animate=animate)
        loose_ids, loose_pos, loose_nrm = self.petals.points(phase, animate=animate)
        solid = self.fixed
        pos = np.concatenate([pos @ turn, loose_pos])
        ids = np.concatenate([np.arange(solid), solid + loose_ids])
        cell, depth, inside = self._cells(pos)
        total = self.rows * self.cols
        near = self._nearest(cell[inside], depth[inside])
        front = np.flatnonzero(inside & (depth <= near[cell] + 0.045))
        edge = np.searchsorted(front, solid)
        held, loose = front[:edge], front[edge:] - solid
        ids, pos, cell, depth = ids[front], pos[front], cell[front], depth[front]
        nrm = (bouquet.nrm[held] + bouquet.nrm_delta[held] * opened[held]) @ turn
        shade = self._shade(ids, pos, normalize(np.concatenate([nrm, loose_nrm[loose]])),
                            sun_shift=sun_shift, phase=phase, animate=animate)
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        material = np.zeros(total, np.int64)
        first = depth == near[cell]
        material[cell[first]] = self.material[ids[first]]
        shape = (self.rows, self.cols)
        near = near.reshape(shape)
        color = color.reshape(*shape, 3) * self._contact(near, material.reshape(shape) == PETAL_M)[..., None] * BRIGHTNESS
        color *= 255.0 / np.maximum(color.max(axis=2, keepdims=True), 255.0)
        return np.clip(color, 0, 255), material.reshape(shape), float(bouquet.open[bouquet.kind == TULIP_M].mean())

    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray,
               sun_shift: float = SUN_SHIFT, phase: float = 0.0, animate: bool = True) -> np.ndarray:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        diffuse = np.maximum((nrm @ KEY_LIGHT + 0.30) / 1.30, 0.0)
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)
        material = self.material[ids]
        shine = self.shine_lut[material]
        ambient = self.ambient_lut[material]
        across = pos[:, 0] * 0.80 + pos[:, 1] * 0.60 - pos[:, 2] * 0.25 + sun_shift
        sun = smoothstep(-0.35, 0.35, np.sin(across * 1.55 + 0.9) + 0.45)
        through = np.maximum(-(nrm @ KEY_LIGHT), 0.0) * self.trans_mask[ids]
        light = (ambient + (1.12 - ambient) * diffuse + TRANSLUCENCY * through) * (1.0 - SUN_SHADOW * (1.0 - sun))
        color = self.color[ids] * light[:, None] * mix(rgb(SHADE_COLOR), rgb(SUN_COLOR), sun) / 255.0
        spec = 255.0 * shine * sun * mirror ** 20
        if animate:
            glint = DEW_PULSE * (0.5 + 0.5 * np.sin(2.0 * phase + pos[:, 0] * 3.0 + pos[:, 1] * 2.0))
            spec = spec + np.where(self.dew_full[ids], 95.0 * glint * sun, 0.0)
        return color + spec[:, None]

    def _contact(self, near: np.ndarray, loose: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(near) & ~loose, near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        depth = np.minimum(filled, CAMERA_DISTANCE + 3.0)
        radius = max(2, round(0.16 / VIEW_WIDTH * self.cols))
        around = box_blur(box_blur(depth, radius, 1), max(1, round(radius * self.cell_w / self.cell_h)), 0)
        soft = 1.0 - OCCLUSION * smoothstep(0.02, 0.85, depth - around)
        return np.where(loose, 1.0, soft * (1.0 - OUTLINE * smoothstep(0.06, 0.35, filled - closest)))


def _find_pil_font(size: int, bold: bool = False):
    paths = WIN_FONT_PATHS_BOLD if bold else WIN_FONT_PATHS_REG
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load_pygame_font(size: int, bold: bool = False):
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    """Renders the bouquet using pure NumPy + either pygame or Pillow backend."""

    def __init__(self, width: int, height: int, backend: str = "auto"):
        self.k = width / WIDTH
        self.size = (width, height)
        if backend == "auto":
            self.backend = "pygame" if PYGAME_AVAILABLE else "pil"
        else:
            self.backend = backend
        if self.backend == "pygame" and not PYGAME_AVAILABLE:
            raise RuntimeError(f"pygame is unavailable: {PYGAME_ERROR}")
        if self.backend == "pil" and not PIL_AVAILABLE:
            raise RuntimeError("Pillow is unavailable.")

        char_size = max(8, round(CHAR_SIZE * self.k))
        if self.backend == "pygame":
            self.font = _load_pygame_font(char_size, BOLD)
            self.cell_w = max(1, self.font.size("0")[0])
            self.hud_font = _load_pygame_font(max(11, round(HUD_SIZE * self.k)))
            self.dust_font = _load_pygame_font(max(8, round(DUST_SIZE * self.k)))
            self.canvas = pygame.Surface(self.size, 0, 32)
        else:
            self.font = _find_pil_font(char_size, BOLD)
            bbox = self.font.getbbox("0")
            self.cell_w = max(1, bbox[2] - bbox[0])
            self.hud_font = _find_pil_font(max(11, round(HUD_SIZE * self.k)))
            self.dust_font = _find_pil_font(max(8, round(DUST_SIZE * self.k)))
        self.cell_h = max(1, round(char_size * LINE_HEIGHT))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self._build_atlas()
        rng = np.random.default_rng(SEED + 1)
        self.grain = rng.random((108, 192, 1)).astype(np.float32)
        x, y = np.meshgrid(np.linspace(0, 1, 108), np.linspace(0, HEIGHT / WIDTH, 192), indexing="ij")
        self.ray_map = (
            np.arctan2(y + 0.20, x + 0.25).astype(np.float32),
            smoothstep(2.0, 0.25, np.hypot(x + 0.25, y + 0.20)).astype(np.float32),
            np.exp(-((x - 0.5) ** 2 / 0.16 + (y - 0.72) ** 2 / 0.30)).astype(np.float32),
        )
        # Dust: x, y, shade_phase, glyph_idx, drift_cycles_y, twinkle_cycles, drift_phase_x
        self.dust = np.column_stack([
            rng.random((DUST_COUNT, 4)),
            rng.choice([1.0, 2.0], DUST_COUNT, p=[0.75, 0.25]),
            rng.choice([1.0, 2.0, 3.0], DUST_COUNT),
            rng.uniform(0, TAU, DUST_COUNT),
        ])
        self._build_dust_glyphs()
        if self.backend == "pygame":
            self.mask = pygame.Surface(self.grid_size, 0, 32)

    def _build_atlas(self) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas_gray = np.zeros((len(chars), self.cell_h, self.cell_w), np.float32)
        self.atlas_u32 = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            if self.backend == "pygame":
                cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
                glyph = self.font.render(ch, True, (255, 255, 255))
                cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
                ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
                gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
                self.atlas_u32[i] = gray * 0x010101
                self.atlas_gray[i] = (CELL_FILL + (1 - CELL_FILL) * ink.T).astype(np.float32)
            else:
                img = Image.new("L", (self.cell_w, self.cell_h), 0)
                draw = ImageDraw.Draw(img)
                bbox = draw.textbbox((0, 0), ch, font=self.font)
                gy = (self.cell_h - (bbox[3] - bbox[1])) // 2 - bbox[1]
                draw.text((0, gy), ch, fill=255, font=self.font)
                ink = np.asarray(img, np.float32) / 255.0
                self.atlas_gray[i] = CELL_FILL + (1 - CELL_FILL) * ink
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    def _build_dust_glyphs(self) -> None:
        if self.backend == "pygame":
            self.dust_glyphs = [self.dust_font.render(ch, True, DUST_COLOR).convert_alpha() for ch in ".+*"]
        else:
            self.dust_glyphs = []
            for ch in ".+*":
                bbox = self.dust_font.getbbox(ch)
                w = max(4, bbox[2] - bbox[0] + 4)
                h = max(4, bbox[3] - bbox[1] + 4)
                img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                draw = ImageDraw.Draw(img)
                draw.text((2 - bbox[0], 2 - bbox[1]), ch, fill=(*DUST_COLOR, 255), font=self.dust_font)
                self.dust_glyphs.append(img)

    def _ray_array(self, phase: float, animate: bool) -> np.ndarray:
        angle, fade, halo = self.ray_map
        shift1 = 0.65 * math.sin(phase) if animate else 0.0
        shift2 = -0.85 * math.sin(phase + 0.5) if animate else 0.0
        pulse = (0.92 + 0.16 * math.sin(phase)) if animate else 1.0
        shafts = 0.5 + 0.28 * np.sin(angle * 23 - 0.891 + shift1) + 0.22 * np.sin(angle * 41 + 0.851 + shift2)
        beams = np.clip(shafts, 0, 1) ** 2 * fade
        glow = RAY_LIGHT * pulse * (0.75 * beams + 0.55 * halo)
        return np.clip(np.maximum(glow[..., None] * rgb(RAY_COLOR), rgb(BACKGROUND)) + self.grain, 0, 255).astype(np.uint8)

    def _hud_lines(self, bloom: float, letters: int) -> list[tuple[str, tuple[int, int, int]]]:
        return [
            (f"tulips {len(TULIPS)}   bloom {bloom:4.0%}", HUD_DIM),
            (f"letters {letters:,}", HUD_DIM),
        ]

    def _compute_chars(self, color: np.ndarray, material: np.ndarray,
                       phase: float, animate: bool, shimmer: bool) -> np.ndarray:
        rows, cols = np.indices(material.shape)
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        shift = round(phase / TAU * 12.0 * TOKEN_SHIMMER_SPEED) if (animate and shimmer) else 0
        char = self.tokens[token, (cols + 5 * rows + shift) % self.token_len[token]]
        char[light < 6] = self.blank
        return char

    def draw(self, t: float = 0.0, animate: bool = True, shimmer: bool = True,
             yaw_offset: float = 0.0, tilt_offset: float = 0.0):
        """Returns pygame.Surface when backend=='pygame', or PIL.Image.Image when backend=='pil'."""
        phase = TAU * (t / LOOP_SECONDS)
        color, material, bloom = self.scene.render(
            phase=phase, animate=animate, yaw_offset=yaw_offset, tilt_offset=tilt_offset
        )
        char = self._compute_chars(color, material, phase, animate, shimmer)
        letters = int((char != self.blank).sum())
        if self.backend == "pygame":
            return self._compose_pygame(color, material, char, bloom, letters, phase, animate)
        return self._compose_pil(color, material, char, bloom, letters, phase, animate)

    def _compose_pygame(self, color, material, char, bloom, letters, phase, animate):
        pixels = self.atlas_u32[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        ray_arr = self._ray_array(phase, animate)
        small = pygame.surfarray.make_surface(ray_arr).convert(self.canvas)
        pygame.transform.smoothscale(small, self.size, self.canvas)
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        self._draw_dust_pygame(material, phase, animate)
        self._draw_hud_pygame(bloom, letters)
        return self.canvas

    def _draw_dust_pygame(self, material: np.ndarray, phase: float, animate: bool) -> None:
        turns = phase / TAU
        for x, y, shade, glow, cy, ctw, px0 in self.dust:
            if animate:
                yy = (y - turns * cy) % 1.0
                xx = (x + 0.025 * math.sin(phase + px0)) % 1.0
                tw = phase * ctw
            else:
                xx, yy, tw = x, y, 0.0
            px, py = xx * self.size[0], yy * self.size[1]
            row, col = int(py // self.cell_h), int(px // self.cell_w)
            if not (0 <= row < material.shape[0] and 0 <= col < material.shape[1]) or material[row, col]:
                continue
            shine = (0.5 + 0.5 * math.sin(TAU * shade + tw)) ** 2 * math.sin(math.pi * yy)
            glyph = self.dust_glyphs[int(glow * 3)]
            glyph.set_alpha(int(255 * shine))
            self.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    def _draw_hud_pygame(self, bloom: float, letters: int) -> None:
        margin = round(HUD_MARGIN * self.k)
        line = round(self.hud_font.get_linesize() * 1.25)
        lines = self._hud_lines(bloom, letters)
        top = self.size[1] - margin - line * len(lines)
        for i, (s, col) in enumerate(lines):
            self.canvas.blit(self.hud_font.render(s, True, col), (margin, top + i * line))

    def _compose_pil(self, color, material, char, bloom, letters, phase, animate):
        ray_arr = self._ray_array(phase, animate).transpose(1, 0, 2)
        bg = Image.fromarray(ray_arr).resize(self.size, Image.Resampling.BILINEAR)
        canvas = np.asarray(bg, np.uint8).copy()

        # Tile glyphs directly in NumPy and multiply by per-cell color (crisp, fast!)
        rows, cols = char.shape
        glyphs = self.atlas_gray[char]  # (rows, cols, cell_h, cell_w)
        rgb_cells = glyphs[..., None] * color[:, :, None, None, :]
        grid = rgb_cells.transpose(0, 2, 1, 3, 4).reshape(rows * self.cell_h, cols * self.cell_w, 3)
        grid = np.clip(grid, 0, 255).astype(np.uint8)
        gh, gw = min(grid.shape[0], self.size[1]), min(grid.shape[1], self.size[0])
        np.maximum(canvas[:gh, :gw], grid[:gh, :gw], out=canvas[:gh, :gw])

        img = Image.fromarray(canvas).convert("RGBA")
        self._draw_dust_pil(img, material, phase, animate)
        self._draw_hud_pil(img, bloom, letters)
        return img.convert("RGB")

    def _draw_dust_pil(self, img: Image.Image, material: np.ndarray, phase: float, animate: bool) -> None:
        turns = phase / TAU
        for x, y, shade, glow, cy, ctw, px0 in self.dust:
            if animate:
                yy = (y - turns * cy) % 1.0
                xx = (x + 0.025 * math.sin(phase + px0)) % 1.0
                tw = phase * ctw
            else:
                xx, yy, tw = x, y, 0.0
            px, py = xx * self.size[0], yy * self.size[1]
            row, col = int(py // self.cell_h), int(px // self.cell_w)
            if not (0 <= row < material.shape[0] and 0 <= col < material.shape[1]) or material[row, col]:
                continue
            shine = (0.5 + 0.5 * math.sin(TAU * shade + tw)) ** 2 * math.sin(math.pi * yy)
            alpha = int(255 * shine)
            if alpha <= 2:
                continue
            glyph = self.dust_glyphs[int(glow * 3)].copy()
            a = glyph.getchannel("A").point(lambda v: (v * alpha) // 255)
            glyph.putalpha(a)
            img.alpha_composite(glyph, (round(px - glyph.width / 2), round(py - glyph.height / 2)))

    def _draw_hud_pil(self, img: Image.Image, bloom: float, letters: int) -> None:
        draw = ImageDraw.Draw(img)
        margin = round(HUD_MARGIN * self.k)
        bbox = self.hud_font.getbbox("Ag")
        line = round((bbox[3] - bbox[1]) * 1.45)
        lines = self._hud_lines(bloom, letters)
        top = self.size[1] - margin - line * len(lines)
        for i, (s, col) in enumerate(lines):
            draw.text((margin, top + i * line), s, fill=(*col, 255), font=self.hud_font)


def run_live(scale: float = LIVE_SCALE) -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        w, h = round(WIDTH * scale), round(HEIGHT * scale)
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
        fit = min(1.0, desk_w * 0.90 / w, desk_h * 0.88 / h)
        win_size = (round(w * fit), round(h * fit))
        window = pygame.display.set_mode(win_size)
        pygame.display.set_caption("Tulip Bouquet — Space: pause | Drag: orbit | C: shimmer | S: save PNG | Esc: quit")
        painter = Painter(w, h, backend="pygame")
        paused = False
        shimmer = True
        sim_t = 0.0
        yaw_offset = 0.0
        tilt_offset = 0.0
        dragging = False
        last_mouse = (0, 0)
        last_time = time.perf_counter()

        while True:
            now = time.perf_counter()
            dt = min(now - last_time, 0.1)
            last_time = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        yaw_offset = tilt_offset = sim_t = 0.0
                    elif event.key == pygame.K_c:
                        shimmer = not shimmer
                    elif event.key == pygame.K_s:
                        out = Path(__file__).with_suffix(".png")
                        pygame.image.save(painter.draw(sim_t, True, shimmer, yaw_offset, tilt_offset), str(out))
                        print(f"Saved snapshot: {out}")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    dragging = True
                    last_mouse = event.pos
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif event.type == pygame.MOUSEMOTION and dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    last_mouse = event.pos
                    yaw_offset += dx * 0.25
                    tilt_offset = max(-25.0, min(25.0, tilt_offset + dy * 0.20))

            if not paused:
                sim_t = (sim_t + dt) % LOOP_SECONDS
            surface = painter.draw(sim_t, animate=True, shimmer=shimmer,
                                   yaw_offset=yaw_offset, tilt_offset=tilt_offset)
            if win_size != (w, h):
                window.blit(pygame.transform.smoothscale(surface, win_size), (0, 0))
            else:
                window.blit(surface, (0, 0))
            pygame.display.flip()
    finally:
        pygame.quit()


def export_png(path: Path, scale: float = 1.0, t: float = 0.0, animate: bool = False) -> None:
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    backend = "pygame" if PYGAME_AVAILABLE else "pil"
    if backend == "pygame":
        pygame.init()
        try:
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
            img = Painter(w, h, backend="pygame").draw(t=t, animate=animate)
            pygame.image.save(img, str(path))
        finally:
            pygame.quit()
    else:
        img = Painter(w, h, backend="pil").draw(t=t, animate=animate)
        img.save(path)
    print(f"Saved PNG: {path} ({w}x{h}, backend={backend})")


def export_gif(path: Path, scale: float = LIVE_SCALE, fps: int = 12, seconds: float = LOOP_SECONDS) -> None:
    if not PIL_AVAILABLE:
        raise RuntimeError("Pillow is required for GIF export.")
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    painter = Painter(w, h, backend="pil")
    total_frames = max(1, round(fps * seconds))
    frames = []
    for i in range(total_frames):
        t = (i / total_frames) * LOOP_SECONDS
        frame = painter.draw(t=t, animate=True, shimmer=True)
        frames.append(frame.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        if (i + 1) % max(1, total_frames // 4) == 0 or i + 1 == total_frames:
            print(f"GIF frame {i + 1}/{total_frames}")
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"Saved GIF: {path} ({w}x{h}, {total_frames} frames @ {fps} fps)")


def export_mp4(path: Path, scale: float = LIVE_SCALE, fps: int = 20, seconds: float = LOOP_SECONDS) -> None:
    import imageio_ffmpeg
    w, h = round(WIDTH * scale), round(HEIGHT * scale)
    # libx264 requires even dimensions
    w -= w % 2
    h -= h % 2
    painter = Painter(w, h, backend="pil")
    total_frames = max(1, round(fps * seconds))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "medium", "-movflags", "+faststart",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(total_frames):
            t = (i / total_frames) * LOOP_SECONDS
            frame = painter.draw(t=t, animate=True, shimmer=True)
            proc.stdin.write(np.asarray(frame, np.uint8).tobytes())
            if (i + 1) % max(1, total_frames // 4) == 0 or i + 1 == total_frames:
                print(f"MP4 frame {i + 1}/{total_frames}")
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed:\n{stderr}")
    print(f"Saved MP4: {path} ({w}x{h}, {total_frames} frames @ {fps} fps)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Animated 3D ASCII Tulip Bouquet")
    parser.add_argument("--png", action="store_true", help="Save a high-res static PNG snapshot")
    parser.add_argument("--gif", action="store_true", help="Export a seamless looping GIF")
    parser.add_argument("--mp4", action="store_true", help="Export a seamless looping MP4 video")
    parser.add_argument("--all", action="store_true", help="Export PNG, GIF, and MP4")
    parser.add_argument("--scale", type=float, default=None, help="Resolution scale (default: 0.5 live/video, 1.0 PNG)")
    parser.add_argument("--fps", type=int, default=None, help="Frames per second for GIF/MP4")
    parser.add_argument("--seconds", type=float, default=LOOP_SECONDS, help="Loop duration in seconds")
    args = parser.parse_args()

    base = Path(__file__).parent
    if args.all or args.png or args.gif or args.mp4:
        if args.all or args.png:
            export_png(base / "tulip_bouquet.png", scale=args.scale or 1.0)
        if args.all or args.gif:
            export_gif(base / "tulip_bouquet.gif", scale=args.scale or LIVE_SCALE,
                       fps=args.fps or 12, seconds=args.seconds)
        if args.all or args.mp4:
            export_mp4(base / "tulip_bouquet.mp4", scale=args.scale or LIVE_SCALE,
                       fps=args.fps or 20, seconds=args.seconds)
        return

    if not PYGAME_AVAILABLE:
        print(f"Live pygame window unavailable ({PYGAME_ERROR}).")
        print("Use --png, --gif, --mp4, or --all (pure NumPy + Pillow + ffmpeg), "
              "or open tulip_bouquet.html in your browser for 60 FPS interactive animation.")
        sys.exit(1)
    run_live(scale=args.scale or LIVE_SCALE)


if __name__ == "__main__":
    main()
