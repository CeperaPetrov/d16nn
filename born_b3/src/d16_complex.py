"""D16 complex arithmetic: nonnegative coordinates in the 0..22.5 degree wedge.

Coordinates (x, y) live exclusively in the closed 22.5-degree fundamental wedge:
    0 <= y <= (sqrt(2) - 1) * x.

The orientation is a 16-bit sector mask (0x0000..0xFFFF) representing elements
and boundaries of the dihedral group Z_8 |>< Z_2 of order 16:
    - Interior of sector s in 0..15 : one bit (1 << s)
    - Boundary (multiples of 22.5°) : two adjacent bits
    - Zero (State::Indifferent)     : 0xFFFF (all 16 orbit positions active)
    - NaN  (State::Undefined)       : 0x0000

All 16 dihedral operations of Z_8 |>< Z_2 act purely on the 16-bit mask
without modifying (x, y).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
from typing import Callable, Optional, Sequence, Tuple, Union

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# =====================================================================
# 1. GEOMETRIC CONSTANTS & STATE DEFINITIONS
# =====================================================================

SQRT2: float = 1.41421356237309504880
INV_SQRT2: float = 0.70710678118654752440
TAN_PI_8: float = 0.41421356237309504880  # sqrt(2) - 1
EPS_BOUND: float = 1e-12

# Split pi/4 so subtracting the nearest axis retains low bits of a RoPE phase.
_PI_OVER_4_HI = float.fromhex("0x1.921fb54400000p-1")
_PI_OVER_4_LO = float.fromhex("0x1.0b4611a626331p-35")

# floor(2*pi * 2**1152). The extra 128 bits beyond the largest binary64
# exponent retain the angle even when a phase is too large for a split multiply.
_TAU_FIXED = int(
    "6487ed5110b4611a62633145c06e0e68948127044533e63a0105df531d89cd91"
    "28a5043cc71a026ef7ca8cd9e69d218d98158536f92f8a1ba7f09ab6b6a8e122"
    "f242dabb312f3f637a262174d31bf6b585ffae5b7a035bf6f71c35fdad44cfd2"
    "d74f9208be258ff324943328f6722d9ee1003e5c50b1df82cc6d241b0e2ae9cd"
    "348b1fd47e9267afc1b2ae91ee51d6cb0", 16
)

MASK_ZERO: int = 0xFFFF  # State 16: Indifferent (Zero)
MASK_NAN: int = 0x0000   # State 17: Undefined (NaN)

# Canonical boundary masks of the real-line subalgebra in D16
REAL_POSITIVE: int = 0x8001
REAL_NEGATIVE: int = 0x0180

STATE_INDIFFERENT: int = 16
STATE_UNDEFINED: int = 17

STATE_LABELS: Tuple[str, ...] = (
    "Sector_0",
    "Sector_1",
    "Sector_2",
    "Sector_3",
    "Sector_4",
    "Sector_5",
    "Sector_6",
    "Sector_7",
    "Sector_8",
    "Sector_9",
    "Sector_10",
    "Sector_11",
    "Sector_12",
    "Sector_13",
    "Sector_14",
    "Sector_15",
    "Indifferent",
    "Undefined",
)


# =====================================================================
# 2. SCALAR 16-BIT MASK & LOCAL CHART HELPERS
# =====================================================================

def rol(mask: int, steps: int = 1) -> int:
    """16-bit circular shift left."""
    steps &= 15
    mask &= 0xFFFF
    return ((mask << steps) | (mask >> ((16 - steps) & 15))) & 0xFFFF


def ror(mask: int, steps: int = 1) -> int:
    """16-bit circular shift right."""
    return rol(mask, -steps)


def reverse_bits(mask: int) -> int:
    """Reverse all 16 bits of a uint16 mask (reflection across 0°/180° axis)."""
    m = mask & 0xFFFF
    m = ((m & 0xFF00) >> 8) | ((m & 0x00FF) << 8)
    m = ((m & 0xF0F0) >> 4) | ((m & 0x0F0F) << 4)
    m = ((m & 0xCCCC) >> 2) | ((m & 0x3333) << 2)
    m = ((m & 0xAAAA) >> 1) | ((m & 0x5555) << 1)
    return m & 0xFFFF


def bit_index(mask: int) -> int:
    """Index of the highest set bit in a 16-bit mask (0 if mask == 0)."""
    m = mask & 0xFFFF
    return (m.bit_length() - 1) if m != 0 else 0


def is_one_hot(mask: int) -> bool:
    """True iff exactly one bit is set in the 16-bit mask."""
    m = mask & 0xFFFF
    return m != 0 and (m & (m - 1)) == 0


def _mask_is_boundary(mask: int) -> bool:
    """True iff mask consists of two circularly adjacent bits in 0..15."""
    m = mask & 0xFFFF
    return m.bit_count() == 2 and any(
        m == ((1 << k) | (1 << ((k + 1) & 15))) for k in range(16)
    )


def even_anchor(mask: int) -> int:
    """Pick one representative sector bit. Boundaries have a unique even bit."""
    m = mask & 0xFFFF
    if is_one_hot(m):
        return bit_index(m)
    for k in range(0, 16, 2):
        if m & (1 << k):
            return k
    return -1


def _finite_value(value: float) -> bool:
    return math.isfinite(value)


def on_bisector(x: float, y: float) -> bool:
    """True iff (x, y) lies on the 22.5-degree boundary y = (sqrt(2) - 1) * x."""
    scale = x if x > y else y
    if not (scale > 0.0) or not _finite_value(scale):
        return False
    nx, ny = x / scale, y / scale
    return abs((nx - ny) - SQRT2 * ny) <= EPS_BOUND * (nx + ny)


def above_bisector(x: float, y: float) -> bool:
    """True iff (x, y) lies strictly above the 22.5-degree bisector."""
    scale = x if x > y else y
    if not (scale > 0.0) or not _finite_value(scale):
        return False
    nx, ny = x / scale, y / scale
    return (nx - ny) < (SQRT2 * ny - EPS_BOUND * nx)


def rotated_sum(a: float, b: float) -> float:
    """Compute (a + b) / sqrt(2) safely without intermediate overflow."""
    scale = a if a > b else b
    if scale == 0.0:
        return 0.0
    return scale * (((a / scale) + (b / scale)) * INV_SQRT2)


def _group_params(k: int) -> Tuple[int, int]:
    """Decompose sector k in 0..15 into (m, p) where T_k = R_{45}^m o C^p."""
    return ((k + 1) // 2) & 7, k & 1


def _group_from_params(m: int, p: int) -> int:
    """Recover sector k in 0..15 from group parameters (m in 0..7, p in 0..1)."""
    return ((2 * (m & 7)) - (p & 1)) & 15


def _group_compose(k1: int, k2: int) -> int:
    """Composition T_{k1} o T_{k2} in Z_8 |>< Z_2."""
    m1, p1 = _group_params(k1)
    m2, p2 = _group_params(k2)
    return _group_from_params(m1 + (-m2 if p1 else m2), p1 ^ p2)


def _group_inverse(k: int) -> int:
    """Inverse transformation T_k^{-1} in Z_8 |>< Z_2."""
    m, p = _group_params(k)
    return _group_from_params(m if p else -m, p)


def _apply_relative(k: int, x: float, y: float) -> Tuple[float, float]:
    """Apply D16 symmetry T_k in a local reference frame without trig functions."""
    m, p = _group_params(k)
    if p:
        y = -y
    if m & 1:
        x, y = (x - y) * INV_SQRT2, (x + y) * INV_SQRT2
    q = (m >> 1) & 3
    if q == 0:
        return x, y
    if q == 1:
        return -y, x
    if q == 2:
        return -x, -y
    return y, -x


def _fold_local_displacement(u: float, v: float) -> Tuple[float, float, int, bool]:
    """Fold signed local displacements (u, v) into the 0..22.5° wedge and sector k."""
    if not (_finite_value(u) and _finite_value(v)):
        return 0.0, 0.0, 0, False
    if u == 0.0 and v == 0.0:
        return 0.0, 0.0, 0, True

    if u > 0.0 and v >= 0.0:
        q, qu, qv = 0, u, v
    elif u <= 0.0 and v > 0.0:
        q, qu, qv = 1, v, -u
    elif u < 0.0 and v <= 0.0:
        q, qu, qv = 2, -u, -v
    else:
        q, qu, qv = 3, -v, u

    odd_oct = qv >= qu
    wx = qv if odd_oct else qu
    wy = qu if odd_oct else qv

    near_diag = above_bisector(wx, wy)
    if not near_diag:
        x, y = wx, wy
        s16 = 4 * q + (3 if odd_oct else 0)
    else:
        x = rotated_sum(wx, wy)
        y = (wx - wy) * INV_SQRT2
        s16 = 4 * q + (2 if odd_oct else 1)

    return x, y, s16, False


# =====================================================================
# 3. SCALAR D16Complex OBJECT
# =====================================================================

@dataclass(frozen=True, slots=True)
class D16Complex:
    """Scalar D16 complex number with coordinates in the [0°, 22.5°] wedge."""

    x: float = 0.0
    y: float = 0.0
    rotation: int = MASK_ZERO

    SQRT2 = SQRT2
    INV_SQRT2 = INV_SQRT2
    TAN_PI_8 = TAN_PI_8
    EPS_BOUND = EPS_BOUND

    def __post_init__(self) -> None:
        raw_x, raw_y, m = self.x, self.y, self.rotation
        if not isinstance(m, int) or not (0 <= m <= 0xFFFF):
            raise ValueError("rotation must be a 16-bit integer mask in 0x0000..0xFFFF")
        if not isinstance(raw_x, Real) or not isinstance(raw_y, Real):
            raise TypeError("x and y must be real numbers")

        x = float(raw_x)
        y = float(raw_y)
        if not (_finite_value(x) and _finite_value(y)):
            raise ValueError("x and y must be finite and nonnegative; use D16Complex.nan() for NaN")
        if x < 0.0 or y < 0.0:
            raise ValueError("x and y must be finite and nonnegative")

        if m == MASK_NAN:
            if x != 0.0 or y != 0.0:
                raise ValueError("NaN mask requires (0,0)")
            object.__setattr__(self, "x", 0.0)
            object.__setattr__(self, "y", 0.0)
            return

        if x == 0.0 and y == 0.0:
            object.__setattr__(self, "x", 0.0)
            object.__setattr__(self, "y", 0.0)
            object.__setattr__(self, "rotation", MASK_ZERO)
            return

        if m == MASK_ZERO:
            raise ValueError("0xFFFF is reserved for zero")

        if is_one_hot(m):
            k = bit_index(m)
            if y > x:
                x, y = y, x
                k = (k + (13 if (k & 1) else 3)) & 15
            if above_bisector(x, y):
                nx = rotated_sum(x, y)
                ny = (x - y) * INV_SQRT2
                x, y = nx, ny
                k ^= 1
            if y <= EPS_BOUND * x:
                y = 0.0
                neighbor = ((k + 1) & 15) if (k & 1) else ((k + 15) & 15)
                m = (1 << k) | (1 << neighbor)
            elif on_bisector(x, y):
                y = TAN_PI_8 * x
                neighbor = ((k + 15) & 15) if (k & 1) else ((k + 1) & 15)
                m = (1 << k) | (1 << neighbor)
            else:
                m = 1 << k

            object.__setattr__(self, "x", x)
            object.__setattr__(self, "y", y)
            object.__setattr__(self, "rotation", m)
            return

        on_y0 = y <= EPS_BOUND * x
        on_bis = (not on_y0) and on_bisector(x, y)
        if not _mask_is_boundary(m) or y > x or (not on_y0 and not on_bis):
            raise ValueError("invalid boundary representation")

        k = even_anchor(m)
        if k < 0:
            raise ValueError("boundary mask incompatible with coordinates")
        neighbor = ((k + 15) & 15) if on_y0 else ((k + 1) & 15)
        expected = (1 << k) | (1 << neighbor)
        if m != expected:
            raise ValueError("boundary mask incompatible with coordinates")

        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", 0.0 if on_y0 else (TAN_PI_8 * x))
        object.__setattr__(self, "rotation", m)

    @staticmethod
    def rol(m: int, n: int = 1) -> int:
        return rol(m, n)

    @staticmethod
    def ror(m: int, n: int = 1) -> int:
        return ror(m, n)

    @staticmethod
    def rotate_left(m: int, n: int = 1) -> int:
        return rol(m, n)

    @staticmethod
    def rotate_right(m: int, n: int = 1) -> int:
        return ror(m, n)

    @staticmethod
    def reverse_bits(m: int) -> int:
        return reverse_bits(m)

    @staticmethod
    def bit_index(m: int) -> int:
        return bit_index(m)

    @staticmethod
    def is_one_hot(m: int) -> bool:
        return is_one_hot(m)

    @staticmethod
    def even_anchor(m: int) -> int:
        return even_anchor(m)

    @staticmethod
    def on_bisector(x: float, y: float) -> bool:
        return on_bisector(x, y)

    @staticmethod
    def above_bisector(x: float, y: float) -> bool:
        return above_bisector(x, y)

    @staticmethod
    def rotated_sum(a: float, b: float) -> float:
        return rotated_sum(a, b)

    @classmethod
    def zero(cls) -> D16Complex:
        return cls(0.0, 0.0, MASK_ZERO)

    @classmethod
    def nan(cls) -> D16Complex:
        return cls(0.0, 0.0, MASK_NAN)

    @classmethod
    def make(cls, x: float, y: float, mask: int) -> D16Complex:
        return cls(x, y, mask)

    @classmethod
    def reduced(cls, x: float, y: float, counter: int) -> D16Complex:
        if not (_finite_value(x) and _finite_value(y)):
            return cls.nan()
        if x == 0.0 and y == 0.0:
            return cls.zero()
        return cls(x, y, counter)

    @classmethod
    def from_xy(cls, logic: float, emotion: float, eps: float = 0.0) -> D16Complex:
        l_val = float(logic)
        e_val = float(emotion)
        if not (_finite_value(l_val) and _finite_value(e_val)):
            return cls.nan()
        if (abs(l_val) + abs(e_val)) <= eps:
            return cls.zero()
        x, y, s16, is_z = _fold_local_displacement(l_val, e_val)
        if is_z:
            return cls.zero()
        return cls.reduced(x, y, 1 << s16)

    def is_zero(self) -> bool:
        return self.rotation == MASK_ZERO

    def is_nan(self) -> bool:
        return self.rotation == MASK_NAN

    @property
    def is_boundary(self) -> bool:
        return self.rotation.bit_count() == 2

    @property
    def norm_squared(self) -> float:
        return self.x * self.x + self.y * self.y

    def state(self) -> int:
        if self.rotation == MASK_ZERO:
            return STATE_INDIFFERENT
        if self.rotation == MASK_NAN:
            return STATE_UNDEFINED
        t = self.rotation & rol(self.rotation, 1)
        return bit_index(t if t != 0 else self.rotation)

    @property
    def state_label(self) -> str:
        return STATE_LABELS[self.state()]

    def to_xy(self) -> Tuple[float, float]:
        if self.is_zero():
            return (0.0, 0.0)
        if self.is_nan():
            return (math.nan, math.nan)
        s = self.state()
        q = s >> 2
        r = s & 3

        is_diag_sector = (r == 1 or r == 2)
        wx = rotated_sum(self.x, self.y) if is_diag_sector else self.x
        wy = ((self.x - self.y) * INV_SQRT2) if is_diag_sector else self.y

        u = wy if r >= 2 else wx
        v = wx if r >= 2 else wy

        if q == 0:
            return (u, v)
        if q == 1:
            return (-v, u)
        if q == 2:
            return (-u, -v)
        return (v, -u)

    def apply_group_op(self, op_id: int) -> D16Complex:
        if self.is_zero() or self.is_nan():
            return self
        op = op_id & 15
        base_m = self.rotation if op < 8 else reverse_bits(self.rotation)
        shift = 2 * (op & 7)
        new_m = rol(base_m, shift)
        obj = object.__new__(D16Complex)
        object.__setattr__(obj, "x", self.x)
        object.__setattr__(obj, "y", self.y)
        object.__setattr__(obj, "rotation", new_m)
        return obj

    def conjugate(self) -> D16Complex:
        return self.apply_group_op(8)

    def negate(self) -> D16Complex:
        return self.apply_group_op(4)

    def multiply(self, other: D16Complex) -> D16Complex:
        if not isinstance(other, D16Complex):
            return NotImplemented
        if self.is_nan() or other.is_nan():
            return self.nan()
        if self.is_zero() or other.is_zero():
            return self.zero()

        ka = even_anchor(self.rotation)
        kb = even_anchor(other.rotation)
        ma, pa = _group_params(ka)
        mb, pb = _group_params(kb)

        ac = self.x * other.x
        bd = self.y * other.y
        ad = self.x * other.y
        bc = self.y * other.x

        counter = rol(0x0001, 2 * ((ma + mb) & 7))

        if pa == pb:
            u = ac - bd
            v = ad + bc
            cross_bisector = above_bisector(u, v)
            if pa == 0:
                if cross_bisector:
                    counter = rol(counter, 1)
            else:
                counter = ror(counter, 1)
                if cross_bisector:
                    counter = ror(counter, 1)

            if cross_bisector:
                out_x = rotated_sum(u, v)
                out_y = (u - v) * INV_SQRT2
            else:
                out_x = u
                out_y = v
        else:
            negative_deviation = (bc < ad) if (pa == 0) else (ad < bc)
            if negative_deviation:
                counter = ror(counter, 1)
            out_x = ac + bd
            out_y = (bc - ad) if (bc >= ad) else (ad - bc)

        if not (_finite_value(out_x) and _finite_value(out_y)):
            return self.nan()
        return self.reduced(out_x, out_y, counter)

    def square(self) -> D16Complex:
        return self.multiply(self)

    def radial_squash(self) -> D16Complex:
        """Compress the wedge radius by a positive scale while preserving its orientation."""
        if self.is_nan() or self.is_zero():
            return self
        r = math.hypot(self.x, self.y)
        factor = 1.0 / (1.0 + r)
        return self.make(self.x * factor, self.y * factor, self.rotation)

    def activate(self, mode: Union[str, Callable[[float, float], float]]) -> D16Complex:
        """Apply sum, rel or a callable to the wedge coordinates."""
        if not callable(mode) and mode not in ("sum", "rel"):
            raise ValueError(f"Unknown D16 activation mode: {mode!r}")
        if self.is_nan() or self.is_zero():
            return self
        if callable(mode):
            factor = float(mode(self.x, self.y))
        elif mode == "sum":
            r = math.hypot(self.x, self.y)
            factor = (self.x + self.y) / (1.0 + r)
        else:  # rel
            factor = self.y / max(self.x, 1e-12)
        if not _finite_value(factor):
            return self.nan()
        if factor == 0.0:
            return self.zero()
        neg = factor < 0.0
        mag = -factor if neg else factor
        out = self.apply_group_op(4) if neg else self
        return self.make(out.x * mag, out.y * mag, out.rotation)

    def add(self, other: D16Complex) -> D16Complex:
        if not isinstance(other, D16Complex):
            return NotImplemented
        if self.is_nan() or other.is_nan():
            return self.nan()
        if self.is_zero():
            return other
        if other.is_zero():
            return self

        ka = even_anchor(self.rotation)
        kb = even_anchor(other.rotation)
        relative_k = _group_compose(_group_inverse(ka), kb)
        c_rel, d_rel = _apply_relative(relative_k, other.x, other.y)
        u, v = self.x + c_rel, self.y + d_rel
        if not (_finite_value(u) and _finite_value(v)):
            return self.nan()
        x, y, delta_k, is_z = _fold_local_displacement(u, v)
        if is_z:
            return self.zero()
        final_k = _group_compose(ka, delta_k)
        return self.reduced(x, y, 1 << final_k)

    def __mul__(self, other: D16Complex) -> D16Complex:
        return self.multiply(other)

    def __add__(self, other: D16Complex) -> D16Complex:
        return self.add(other)

    def __sub__(self, other: D16Complex) -> D16Complex:
        if not isinstance(other, D16Complex):
            return NotImplemented
        return self.add(other.negate())

    def __neg__(self) -> D16Complex:
        return self.negate()

    def __abs__(self) -> float:
        if self.is_nan():
            return math.nan
        if self.is_zero():
            return 0.0
        return math.hypot(self.x, self.y)

    def __repr__(self) -> str:
        return f"D16Complex(x={self.x!r}, y={self.y!r}, rotation=0x{self.rotation:04X})"


# =====================================================================
# 4. VECTORIZED PYTORCH TENSOR ARITHMETIC & AUTOGRAD (D16ComplexTensor)
# =====================================================================

if _HAS_TORCH:

    def rol_u16(m: torch.Tensor, n: int = 1) -> torch.Tensor:
        """Vectorized 16-bit circular shift left."""
        n &= 15
        return ((m << n) | (m >> ((16 - n) & 15))) & 0xFFFF

    def ror_u16(m: torch.Tensor, n: int = 1) -> torch.Tensor:
        """Vectorized 16-bit circular shift right."""
        return rol_u16(m, (16 - (n & 15)) & 15)

    @lru_cache(maxsize=None)
    def _reverse_bits_table(device: torch.device) -> torch.Tensor:
        if device.type != "cpu":
            return _reverse_bits_table(torch.device("cpu")).to(device)
        return torch.tensor(
            [reverse_bits(mask) for mask in range(1 << 16)],
            dtype=torch.int32,
            device=device,
        )

    def reverse_bits_u16(m: torch.Tensor) -> torch.Tensor:
        """Vectorized 16-bit bit reversal."""
        idx = m if m.dtype in (torch.int32, torch.int64) else m.to(torch.int32)
        out = _reverse_bits_table(m.device)[idx & 0xFFFF]
        return out if out.dtype == m.dtype else out.to(m.dtype)

    @lru_cache(maxsize=None)
    def _bit_index_table(device: torch.device) -> torch.Tensor:
        if device.type != "cpu":
            return _bit_index_table(torch.device("cpu")).to(device)
        return torch.tensor(
            [bit_index(mask) for mask in range(1 << 16)],
            dtype=torch.long,
            device=device,
        )

    @lru_cache(maxsize=None)
    def _even_anchor_table(device: torch.device) -> torch.Tensor:
        if device.type != "cpu":
            return _even_anchor_table(torch.device("cpu")).to(device)
        return torch.tensor(
            [even_anchor(mask) for mask in range(1 << 16)],
            dtype=torch.long,
            device=device,
        )

    @lru_cache(maxsize=None)
    def _state_table(device: torch.device) -> torch.Tensor:
        if device.type != "cpu":
            return _state_table(torch.device("cpu")).to(device)
        states = []
        for mask in range(1 << 16):
            if mask == MASK_ZERO:
                states.append(STATE_INDIFFERENT)
            elif mask == MASK_NAN:
                states.append(STATE_UNDEFINED)
            else:
                t = mask & rol(mask, 1)
                states.append(bit_index(t if t != 0 else mask))
        return torch.tensor(states, dtype=torch.long, device=device)

    def bit_index_u16(m: torch.Tensor) -> torch.Tensor:
        """Vectorized index of highest set bit in uint16 mask."""
        return _bit_index_table(m.device)[m.to(torch.long) & 0xFFFF]

    def is_one_hot_u16(m: torch.Tensor) -> torch.Tensor:
        """Vectorized one-hot check for uint16 mask."""
        return (m != 0) & ((m & (m - 1)) == 0)

    def even_anchor_u16(m: torch.Tensor) -> torch.Tensor:
        """Vectorized representative bit extraction (unique even bit on boundaries)."""
        return _even_anchor_table(m.device)[m.to(torch.long) & 0xFFFF]

    def state_u16(m: torch.Tensor) -> torch.Tensor:
        """Vectorized canonical state in 0..17 from 16-bit mask."""
        return _state_table(m.device)[m.to(torch.long) & 0xFFFF]

    def on_bisector_d16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        valid = (x > 0.0) & torch.isfinite(x) & (y >= 0.0) & (y <= x)
        safe_x = torch.where(valid, x, 1.0)
        ny = y / safe_x
        return valid & (((1.0 - ny) - SQRT2 * ny).abs() <= EPS_BOUND * (1.0 + ny))

    def above_bisector_d16(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        scale = torch.maximum(x, y)
        valid = (scale > 0.0) & torch.isfinite(scale)
        safe_scale = torch.where(valid, scale, torch.ones_like(scale))
        nx = x / safe_scale
        ny = y / safe_scale
        return valid & ((nx - ny) < (SQRT2 * ny - EPS_BOUND * nx))

    def rotated_sum_d16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        scale = torch.maximum(a, b)
        nonzero = scale > 0.0
        safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
        res = safe_scale * (((a / safe_scale) + (b / safe_scale)) * INV_SQRT2)
        return torch.where(nonzero, res, torch.zeros_like(a))

    @lru_cache(maxsize=None)
    def _reduced_mask_table(device: torch.device) -> torch.Tensor:
        """48-entry int32 table: [0..15] interior, [16..31] y=0 boundary, [32..47] 22.5° bisector."""
        if device.type != "cpu":
            return _reduced_mask_table(torch.device("cpu")).to(device)
        interior = [1 << k for k in range(16)]
        on_y0 = [
            (1 << k) | (1 << (((k + 1) if (k & 1) else (k + 15)) & 15))
            for k in range(16)
        ]
        on_bis = [
            (1 << k) | (1 << (((k + 15) if (k & 1) else (k + 1)) & 15))
            for k in range(16)
        ]
        return torch.tensor(interior + on_y0 + on_bis, dtype=torch.int32, device=device)

    def d16_reduced_u16(
        x: torch.Tensor,
        y: torch.Tensor,
        k_counter: torch.Tensor,
        is_zero: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        finite = torch.isfinite(x) & torch.isfinite(y)
        z_mask = finite & (is_zero | ((x == 0.0) & (y == 0.0)))
        active = finite & (~z_mask)
        zero_out = ~active

        on_y0 = active & (y <= EPS_BOUND * x)
        on_bis = active & (~on_y0) & on_bisector_d16(x, y)

        idx = torch.add(k_counter.to(torch.int32) & 15, on_y0, alpha=16)
        idx.add_(on_bis, alpha=32)
        mask = _reduced_mask_table(x.device)[idx]
        mask.masked_fill_(z_mask, MASK_ZERO)
        mask.masked_fill_(~finite, MASK_NAN)

        ox = x.masked_fill(zero_out, 0.0)
        oy = torch.where(on_bis, ox * TAN_PI_8, y).masked_fill(zero_out | on_y0, 0.0)
        return ox, oy, mask

    def _d16_make_unchecked(
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold validated finite nonnegative (x, y) and u16 mask into the [0°, 22.5°] wedge."""
        nan_mask = mask == MASK_NAN
        is_zero = (x == 0.0) & (y == 0.0) & (~nan_mask)
        k = even_anchor_u16(mask).to(torch.int32)

        swap_xy = y > x
        nx = torch.where(swap_xy, y, x)
        ny = torch.where(swap_xy, x, y)
        k = torch.where(swap_xy, (k + torch.where((k & 1) != 0, 13, 3)) & 15, k)

        valid = nx > 0.0
        safe_nx = torch.where(valid, nx, 1.0)
        ratio = ny / safe_nx
        fold_bis = valid & ((1.0 - ratio) < (SQRT2 * ratio - EPS_BOUND))
        fx = torch.where(fold_bis, safe_nx * ((1.0 + ratio) * INV_SQRT2), nx)
        fy = torch.where(fold_bis, (nx - ny) * INV_SQRT2, ny)
        k = k ^ fold_bis.to(torch.int32)

        rx, ry, rmask = d16_reduced_u16(fx, fy, k, is_zero)
        rmask.masked_fill_(nan_mask, MASK_NAN)
        return rx.masked_fill(nan_mask, 0.0), ry.masked_fill(nan_mask, 0.0), rmask

    def d16_make_u16(
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized port of D16Complex::make(x, y, mask)."""
        if bool(((~torch.isfinite(x)) | (~torch.isfinite(y)) | (x < 0.0) | (y < 0.0)).any()):
            raise ValueError("x and y must be finite and nonnegative")
        if bool(((mask == MASK_NAN) & ((x != 0.0) | (y != 0.0))).any()):
            raise ValueError("NaN mask requires (0,0)")
        is_zero = (x == 0.0) & (y == 0.0) & (mask != MASK_NAN)
        if bool(((~is_zero) & (mask == MASK_ZERO)).any()):
            raise ValueError("0xFFFF is reserved for zero")
        return _d16_make_unchecked(x, y, mask)

    def d16_from_xy_u16(
        logic: torch.Tensor,
        emotion: torch.Tensor,
        eps: Union[float, torch.Tensor, str] = 0.0,
        rel: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized encoding of (logic, emotion) into (x, y) in [0°, 22.5°] and u16 mask."""
        abs_l = logic.abs()
        abs_e = emotion.abs()
        if isinstance(eps, str):
            if eps != "auto":
                raise ValueError(f"Unknown eps mode: {eps!r}")
            if rel <= 0.0:
                is_zero = torch.zeros((), dtype=torch.bool, device=logic.device)
            else:
                rms = (logic.square() + emotion.square()).mean(dim=-1, keepdim=True).sqrt()
                is_zero = (abs_l + abs_e) <= (rms * rel)
        elif isinstance(eps, (int, float)) and eps == 0.0:
            is_zero = torch.zeros((), dtype=torch.bool, device=logic.device)
        else:
            is_zero = (abs_l + abs_e) <= eps

        q0 = (logic > 0.0) & (emotion >= 0.0)
        q1 = (logic <= 0.0) & (emotion > 0.0)
        q2 = (logic < 0.0) & (emotion <= 0.0)

        odd_oct = torch.where(q0 | q2, abs_e >= abs_l, abs_l >= abs_e)
        wx = torch.maximum(abs_l, abs_e)
        wy = torch.minimum(abs_l, abs_e)

        valid = (wx > 0.0) & torch.isfinite(wx)
        safe_wx = torch.where(valid, wx, 1.0)
        ny = wy / safe_wx
        near_diag = valid & ((1.0 - ny) < (SQRT2 * ny - EPS_BOUND))
        x = torch.where(near_diag, safe_wx * ((1.0 + ny) * INV_SQRT2), wx)
        y = torch.where(near_diag, (wx - wy) * INV_SQRT2, wy)

        q = torch.full(wx.shape, 3, dtype=torch.int32, device=wx.device)
        q.masked_fill_(q2, 2)
        q.masked_fill_(q1, 1)
        q.masked_fill_(q0, 0)
        s16 = (q << 2).bitwise_or_((odd_oct.to(torch.int32) * 3) ^ near_diag.to(torch.int32))

        return d16_reduced_u16(x, y, s16, is_zero)

    def d16_to_xy_u16(
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized decoding from (x, y, mask_u16) back to Cartesian (Re, Im)."""
        s = state_u16(mask)
        is_zero = (mask == MASK_ZERO) | (s == STATE_INDIFFERENT)
        is_nan = (mask == MASK_NAN) | (s == STATE_UNDEFINED)

        q = s >> 2
        r = s & 3

        is_diag = (r == 1) | (r == 2)
        wx = torch.where(is_diag, rotated_sum_d16(x, y), x)
        wy = torch.where(is_diag, (x - y) * INV_SQRT2, y)

        u = torch.where(r >= 2, wy, wx)
        v = torch.where(r >= 2, wx, wy)

        re = torch.where(q == 0, u, torch.where(q == 1, -v, torch.where(q == 2, -u, v)))
        im = torch.where(q == 0, v, torch.where(q == 1, u, torch.where(q == 2, -v, -u)))

        re = torch.where(is_zero, torch.zeros_like(re), re)
        im = torch.where(is_zero, torch.zeros_like(im), im)
        re = torch.where(is_nan, torch.full_like(re, float("nan")), re)
        im = torch.where(is_nan, torch.full_like(im, float("nan")), im)
        return re, im

    def d16_multiply_u16(
        ax: torch.Tensor,
        ay: torch.Tensor,
        am: torch.Tensor,
        bx: torch.Tensor,
        by: torch.Tensor,
        bm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized local multiplication inside the [0°, 22.5°] fundamental wedge."""
        is_nan = (am == MASK_NAN) | (bm == MASK_NAN)
        is_zero = (~is_nan) & ((am == MASK_ZERO) | (bm == MASK_ZERO))
        ma, pa = _chart_parameters(am)
        mb, pb = _chart_parameters(bm)

        ac = ax * bx
        bd = ay * by
        ad = ax * by
        bc = ay * bx

        base_k = ((ma + mb) & 7) << 1
        same_p = pa == pb

        u = ac - bd
        v = ad + bc
        cross_bis = above_bisector_d16(u, v)
        k_same_p0 = torch.where(cross_bis, (base_k + 1) & 15, base_k)
        k_same_p1 = torch.where(cross_bis, (base_k + 14) & 15, (base_k + 15) & 15)
        k_same = torch.where(pa, k_same_p1, k_same_p0)
        ox_same = torch.where(cross_bis, rotated_sum_d16(u, v), u)
        oy_same = torch.where(cross_bis, (u - v) * INV_SQRT2, v)

        neg_dev = torch.where(pa, ad < bc, bc < ad)
        k_diff = torch.where(neg_dev, (base_k + 15) & 15, base_k)
        ox_diff = ac + bd
        oy_diff = (bc - ad).abs()

        out_x = torch.where(same_p, ox_same, ox_diff)
        out_y = torch.where(same_p, oy_same, oy_diff)
        out_k = torch.where(same_p, k_same, k_diff)
        rx, ry, rm = d16_reduced_u16(out_x, out_y, out_k, is_zero)
        return (
            rx.masked_fill(is_nan, 0.0),
            ry.masked_fill(is_nan, 0.0),
            rm.masked_fill(is_nan, MASK_NAN),
        )

    @lru_cache(maxsize=None)
    def _dihedral_op_table(device: torch.device) -> torch.Tensor:
        """16 x 65536 int32 lookup table for all Z_8 |>< Z_2 actions on 16-bit masks."""
        if device.type != "cpu":
            return _dihedral_op_table(torch.device("cpu")).to(device)
        m = torch.arange(1 << 16, dtype=torch.int32, device=device)
        rev = _reverse_bits_table(device)
        rows = []
        for refl in (0, 1):
            base = rev if refl else m
            for turn in range(8):
                shift = turn * 2
                rows.append(
                    base if shift == 0 else (((base << shift) | (base >> (16 - shift))) & MASK_ZERO)
                )
        return torch.stack(rows, dim=0)

    def apply_group_op_u16(m: torch.Tensor, op_id: int) -> torch.Tensor:
        """Apply Z_8 |>< Z_2 element op_id in 0..15 purely to 16-bit mask tensor."""
        idx = m if m.dtype in (torch.int32, torch.int64) else m.to(torch.int32)
        out = _dihedral_op_table(m.device)[op_id & 15][idx & 0xFFFF]
        return out if out.dtype == m.dtype else out.to(m.dtype)

    # =====================================================================
    # 5. ENCAPSULATED LOCAL CHARTS, AUTOGRAD & REAL-AXIS SUBALGEBRA
    # =====================================================================

    @lru_cache(maxsize=None)
    def _chart_table(device: torch.device) -> torch.Tensor:
        """Pack chart turns into bits 0–2 and reflection into bit 3 for every u16 mask."""
        if device.type != "cpu":
            return _chart_table(torch.device("cpu")).to(device)
        charts = []
        for mask in range(1 << 16):
            anchor = 0 if mask in (MASK_ZERO, MASK_NAN) else even_anchor(mask)
            charts.append((((anchor + 1) // 2) & 7) | ((anchor & 1) << 3))
        return torch.tensor(charts, dtype=torch.uint8, device=device)

    def _chart_parameters(rotation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract 45-degree turn index (0..7) and reflection flag from a 16-bit mask."""
        idx = rotation if rotation.dtype in (torch.int32, torch.int64) else rotation.to(torch.int32)
        chart = _chart_table(rotation.device)[idx]
        return (chart & 7).to(torch.int32), (chart & 8) != 0

    @lru_cache(maxsize=None)
    def _rotation_basis_table(
        device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if device.type != "cpu":
            cos_cpu, sin_cpu = _rotation_basis_table(torch.device("cpu"), dtype)
            return cos_cpu.to(device), sin_cpu.to(device)
        cos_table = torch.tensor(
            (1.0, INV_SQRT2, 0.0, -INV_SQRT2, -1.0, -INV_SQRT2, 0.0, INV_SQRT2),
            dtype=dtype,
            device=device,
        )
        sin_table = torch.tensor(
            (0.0, INV_SQRT2, 1.0, INV_SQRT2, 0.0, -INV_SQRT2, -1.0, -INV_SQRT2),
            dtype=dtype,
            device=device,
        )
        return cos_table, sin_table

    def _rotation_basis(turns: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        cos_table, sin_table = _rotation_basis_table(turns.device, dtype)
        return cos_table[turns], sin_table[turns]

    def _from_chart(
        x: torch.Tensor, y: torch.Tensor, rotation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        turns, reflected = _chart_parameters(rotation)
        cos, sin = _rotation_basis(turns, x.dtype)
        y_oriented = torch.where(reflected, -y, y)
        return cos * x - sin * y_oriented, sin * x + cos * y_oriented

    def _between_charts(
        x: torch.Tensor,
        y: torch.Tensor,
        src_turns: torch.Tensor,
        src_reflected: torch.Tensor,
        dst_turns: torch.Tensor,
        dst_reflected: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform local coordinates directly from one D16 chart into another."""
        cos, sin = _rotation_basis((src_turns - dst_turns) & 7, x.dtype)
        y_oriented = torch.where(src_reflected, -y, y)
        nx = cos * x - sin * y_oriented
        ny = sin * x + cos * y_oriented
        return nx, torch.where(dst_reflected, -ny, ny)
    
    def _compose_chart_mask(
        local_mask: torch.Tensor, turns: torch.Tensor, reflected: torch.Tensor
    ) -> torch.Tensor:
        """Compose a local mask with a chart's reflection and 45-degree turns."""
        lm = (
            local_mask
            if local_mask.dtype in (torch.int32, torch.int64)
            else local_mask.to(torch.int32)
        )
        t32 = turns if turns.dtype == torch.int32 else turns.to(torch.int32)
        chart = (t32 & 7) | (reflected.to(torch.int32) << 3)
        out = _dihedral_op_table(local_mask.device)[chart, lm & 0xFFFF]
        return out if out.dtype == local_mask.dtype else out.to(local_mask.dtype)

    def _unit_wedge(angle: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unit rotor at a local angle in [0, pi/8], via Padé [5/6] and Cayley."""
        h = angle.double() * 0.5
        a = h.square()
        tangent = h * (10395 + a * (-1260 + 21 * a)) / (10395 + a * (-4725 + a * (210 - a)))
        t2 = tangent.square()
        inv = (1 + t2).reciprocal()
        return ((1 - t2) * inv).to(angle.dtype), ((2 * tangent) * inv).to(angle.dtype)

    def _reduce_large_phase(value: float) -> float:
        """Reduce a finite binary64 angle to [-pi, pi] using exact integer arithmetic."""
        numerator, denominator = value.as_integer_ratio()
        scaled = (numerator << 1152) // denominator
        remainder = scaled % _TAU_FIXED
        if 2 * remainder > _TAU_FIXED:
            remainder -= _TAU_FIXED
        return remainder / (1 << 1152)

    def _angle_gradient(
        x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, grad_x: torch.Tensor, grad_y: torch.Tensor
    ) -> torch.Tensor:
        # An increasing global angle traverses a reflected chart in reverse.
        _, reflected = _chart_parameters(mask)
        tangent = x * grad_y - y * grad_x
        return torch.where(reflected, -tangent, tangent).masked_fill(mask == MASK_NAN, 0)

    class _FromPhase(torch.autograd.Function):
        @staticmethod
        def forward(ctx, phase: torch.Tensor):
            angle = phase.double()
            finite = torch.isfinite(angle)
            # Within this range the integer turn times the high part is exact.
            large = finite & (angle.abs() > 2**20)
            if large.any():
                reduced = [_reduce_large_phase(value) for value in angle[large].tolist()]
                angle = angle.masked_scatter(large, angle.new_tensor(reduced))
            turns = (angle * (4 / math.pi)).round().masked_fill(~finite, 0)
            delta = (angle - turns * _PI_OVER_4_HI) - turns * _PI_OVER_4_LO
            half_step = math.pi / 8
            step = torch.where(
                delta > half_step, 1.0, torch.where(delta < -half_step, -1.0, 0.0)
            ).masked_fill(~finite, 0.0)
            turns = turns + step
            delta = (angle - turns * _PI_OVER_4_HI) - turns * _PI_OVER_4_LO
            sector = (2 * turns.to(torch.int32) - (delta < 0).int()) & 15
            x, y = _unit_wedge(delta.abs())
            x, y, mask = d16_reduced_u16(x, y, sector, angle.new_zeros((), dtype=torch.bool))
            x, y = x.to(phase.dtype), y.to(phase.dtype)
            ctx.save_for_backward(x, y, mask)
            ctx.mark_non_differentiable(mask)
            return x, y, mask

        @staticmethod
        def backward(ctx, grad_x, grad_y, _grad_mask):
            x, y, mask = ctx.saved_tensors
            return _angle_gradient(x, y, mask, grad_x, grad_y)

    def _bounded_cayley_argument(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        invert = t.abs() > 1
        reciprocal = torch.where(invert, t, 1.0).reciprocal()
        return torch.where(invert, reciprocal, t), invert

    class _FromCayley(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            u, invert = _bounded_cayley_argument(t)
            u2 = u.square()
            inv = (1 + u2).reciprocal()
            real = (1 - u2) * inv
            # C(t) = -conj(C(1/t)) for the reciprocal branch.
            real = torch.where(invert, -real, real).masked_fill(~torch.isfinite(t), float("nan"))
            x, y, mask = d16_from_xy_u16(real, (2 * u) * inv)
            ctx.save_for_backward(t, x, y, mask)
            ctx.mark_non_differentiable(mask)
            return x, y, mask

        @staticmethod
        def backward(ctx, grad_x, grad_y, _grad_mask):
            t, x, y, mask = ctx.saved_tensors
            u, invert = _bounded_cayley_argument(t)
            speed = 2 / (1 + u.square())
            speed = torch.where(invert, (speed * u) * u, speed).masked_fill(mask == MASK_NAN, 0)
            return _angle_gradient(x, y, mask, grad_x, grad_y) * speed

    class _PackComplex(torch.autograd.Function):
        @staticmethod
        def forward(ctx, real: torch.Tensor, imag: torch.Tensor):
            x, y, rotation = d16_from_xy_u16(real, imag)
            ctx.save_for_backward(rotation)
            ctx.re_shape = real.shape
            ctx.im_shape = imag.shape
            ctx.mark_non_differentiable(rotation)
            return x, y, rotation

        @staticmethod
        def backward(ctx, grad_x, grad_y, _grad_rotation):
            (rotation,) = ctx.saved_tensors
            grad_re, grad_im = _from_chart(grad_x, grad_y, rotation)
            undefined = rotation == MASK_NAN
            grad_re = grad_re.masked_fill(undefined, 0.0)
            grad_im = grad_im.masked_fill(undefined, 0.0)
            return grad_re.sum_to_size(ctx.re_shape), grad_im.sum_to_size(ctx.im_shape)

    class _MultiplyComplex(torch.autograd.Function):
        @staticmethod
        def forward(ctx, ax, ay, ar, bx, by, br):
            zx, zy, zr = d16_multiply_u16(ax, ay, ar, bx, by, br)
            ctx.save_for_backward(ax, ay, ar, bx, by, br, zr)
            ctx.mark_non_differentiable(zr)
            return zx, zy, zr

        @staticmethod
        def backward(ctx, grad_x, grad_y, _grad_rotation):
            ax, ay, ar, bx, by, br, rotation = ctx.saved_tensors
            need_a = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
            need_b = ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
            if not (need_a or need_b):
                return None, None, None, None, None, None

            rot_turns, rot_reflected = _chart_parameters(rotation)
            a_turns, a_reflected = _chart_parameters(ar)
            b_turns, b_reflected = _chart_parameters(br)
            cos, sin = _rotation_basis((rot_turns - a_turns - b_turns) & 7, grad_x.dtype)
            gy_o = torch.where(rot_reflected, -grad_y, grad_y)
            rgx = cos * grad_x - sin * gy_o
            rgy = sin * grad_x + cos * gy_o
            undefined = rotation == MASK_NAN

            def operand_gradient(x, y, op_reflected, other_x, other_y, other_reflected):
                oy = torch.where(other_reflected, -other_y, other_y)
                local_x = rgx * other_x + rgy * oy
                local_y = rgy * other_x - rgx * oy
                local_y = torch.where(op_reflected, -local_y, local_y)
                return (
                    local_x.masked_fill(undefined, 0).sum_to_size(x.shape),
                    local_y.masked_fill(undefined, 0).sum_to_size(y.shape),
                )

            grad_ax = grad_ay = grad_bx = grad_by = None
            if need_a:
                grad_ax, grad_ay = operand_gradient(ax, ay, a_reflected, bx, by, b_reflected)
            if need_b:
                grad_bx, grad_by = operand_gradient(bx, by, b_reflected, ax, ay, a_reflected)
            return grad_ax, grad_ay, None, grad_bx, grad_by, None

    class _AddComplex(torch.autograd.Function):
        @staticmethod
        def forward(ctx, ax, ay, ar, bx, by, br):
            a_turns, a_reflected = _chart_parameters(ar)
            b_turns, b_reflected = _chart_parameters(br)
            bx_in_a, by_in_a = _between_charts(
                bx, by, b_turns, b_reflected, a_turns, a_reflected
            )
            lx, ly, lrot = d16_from_xy_u16(ax + bx_in_a, ay + by_in_a)

            rotation = _compose_chart_mask(lrot, a_turns, a_reflected)
            rotation = torch.where(ar == MASK_ZERO, br, torch.where(br == MASK_ZERO, ar, rotation))
            undefined = (ar == MASK_NAN) | (br == MASK_NAN)
            rotation = rotation.masked_fill(undefined, MASK_NAN)
            x = torch.where(ar == MASK_ZERO, bx, torch.where(br == MASK_ZERO, ax, lx))
            y = torch.where(ar == MASK_ZERO, by, torch.where(br == MASK_ZERO, ay, ly))

            ctx.save_for_backward(ar, br, rotation)
            ctx.mark_non_differentiable(rotation)
            return x.masked_fill(undefined, 0), y.masked_fill(undefined, 0), rotation

        @staticmethod
        def backward(ctx, grad_x, grad_y, _grad_rotation):
            ar, br, rotation = ctx.saved_tensors
            rot_turns, rot_reflected = _chart_parameters(rotation)
            undefined = rotation == MASK_NAN

            def operand_gradient(mask):
                op_turns, op_reflected = _chart_parameters(mask)
                local_x, local_y = _between_charts(
                    grad_x, grad_y, rot_turns, rot_reflected, op_turns, op_reflected
                )
                return (
                    local_x.masked_fill(undefined, 0).sum_to_size(mask.shape),
                    local_y.masked_fill(undefined, 0).sum_to_size(mask.shape),
                )

            grad_ax = grad_ay = grad_bx = grad_by = None
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
                grad_ax, grad_ay = operand_gradient(ar)
            if ctx.needs_input_grad[3] or ctx.needs_input_grad[4]:
                grad_bx, grad_by = operand_gradient(br)
            return grad_ax, grad_ay, None, grad_bx, grad_by, None

    def _real_magnitude(
        magnitude: torch.Tensor,
        negative: torch.Tensor,
        undefined: torch.Tensor,
    ) -> "D16ComplexTensor":
        undefined = undefined | ~torch.isfinite(magnitude)
        zero = magnitude == 0
        negative_mask = torch.full((), REAL_NEGATIVE, device=magnitude.device, dtype=torch.int32)
        positive_mask = torch.full_like(negative_mask, REAL_POSITIVE)
        rotation = torch.where(negative, negative_mask, positive_mask)
        rotation = torch.where(zero, MASK_ZERO, rotation)
        rotation = torch.where(undefined, MASK_NAN, rotation)
        x = torch.where(negative & zero, -magnitude, magnitude)
        x = torch.where(undefined, 0.0, x)
        return D16ComplexTensor(x, x.new_zeros(()).expand_as(x), rotation)

    def _from_real(value: torch.Tensor) -> "D16ComplexTensor":
        negative = value < 0
        magnitude = torch.where(negative, -value, value)
        return _real_magnitude(magnitude, negative, ~torch.isfinite(value))

    def _scale_wedge(z: "D16ComplexTensor", scale: Union[float, int, torch.Tensor]) -> "D16ComplexTensor":
        """Scale a D16ComplexTensor by a real scalar or tensor (handling negative scales via 180° shift)."""
        if not isinstance(scale, torch.Tensor):
            s = (
                float(scale)
                if z.dtype == torch.float64
                else float(torch.tensor(scale, dtype=z.dtype).item())
            )
            if math.isfinite(s):
                neg = s < 0.0
                mag = -s if neg else s
                x = z.x * mag
                y = z.y * mag
                undefined = z.is_nan() | ~torch.isfinite(x) | ~torch.isfinite(y)
                rot = apply_group_op_u16(z.rotation, 4) if neg else z.rotation
                mask = torch.where((x == 0) & (y == 0), MASK_ZERO, rot)
                return D16ComplexTensor(
                    x.masked_fill(undefined, 0),
                    y.masked_fill(undefined, 0),
                    mask.masked_fill(undefined, MASK_NAN),
                )
            scale_t = z.x.new_tensor(scale)
        else:
            scale_t = scale.to(device=z.device)
        neg = scale_t < 0
        mag = torch.where(neg, -scale_t, scale_t)
        x = (z.x * mag).to(z.dtype)
        y = (z.y * mag).to(z.dtype)
        undefined = z.is_nan() | ~torch.isfinite(scale_t) | ~torch.isfinite(x) | ~torch.isfinite(y)
        rot = torch.where(neg, apply_group_op_u16(z.rotation, 4), z.rotation)
        mask = torch.where((x == 0) & (y == 0), MASK_ZERO, rot)
        return D16ComplexTensor(
            x.masked_fill(undefined, 0),
            y.masked_fill(undefined, 0),
            mask.masked_fill(undefined, MASK_NAN),
        )

    @dataclass(frozen=True, eq=False)
    class _RMSStatistics:
        scale: torch.Tensor
        scaled_sum_squares: torch.Tensor
        count: int

        def merge(self, other: "_RMSStatistics") -> "_RMSStatistics":
            scale = torch.maximum(self.scale, other.scale)
            divisor = scale.masked_fill(scale == 0, 1.0)
            squares = (
                self.scaled_sum_squares * (self.scale / divisor).square()
                + other.scaled_sum_squares * (other.scale / divisor).square()
            )
            return _RMSStatistics(scale, squares, self.count + other.count)

    class D16ComplexTensor:
        """Vectorized PyTorch container of D16Complex objects with full autograd and operator encapsulation."""

        __slots__ = ("x", "y", "rotation")

        def __init__(self, x: torch.Tensor, y: torch.Tensor, rotation: torch.Tensor) -> None:
            self.x = x
            self.y = y
            self.rotation = rotation

        # --- Constructors & Encodings ---

        @classmethod
        def zeros(
            cls,
            shape: Union[int, Sequence[int], torch.Size],
            *,
            dtype: torch.dtype = torch.float32,
            device: Optional[Union[str, torch.device]] = None,
        ) -> "D16ComplexTensor":
            if isinstance(shape, int):
                shape = (shape,)
            x = torch.zeros(shape, dtype=dtype, device=device)
            mask = torch.full(shape, MASK_ZERO, dtype=torch.int32, device=x.device)
            return cls(x, torch.zeros_like(x), mask)

        @classmethod
        def ones(
            cls,
            shape: Union[int, Sequence[int], torch.Size],
            *,
            dtype: torch.dtype = torch.float32,
            device: Optional[Union[str, torch.device]] = None,
        ) -> "D16ComplexTensor":
            """Create a D16ComplexTensor of multiplicative identities (x=1, y=0, rotation=REAL_POSITIVE)."""
            if isinstance(shape, int):
                shape = (shape,)
            x = torch.ones(shape, dtype=dtype, device=device)
            mask = torch.full(shape, REAL_POSITIVE, dtype=torch.int32, device=x.device)
            return cls(x, torch.zeros_like(x), mask)

        @classmethod
        def zeros_like(
            cls,
            other: Union["D16ComplexTensor", torch.Tensor],
            *,
            dtype: Optional[torch.dtype] = None,
            device: Optional[Union[str, torch.device]] = None,
        ) -> "D16ComplexTensor":
            ref = other.x if isinstance(other, D16ComplexTensor) else other
            target_dtype = ref.dtype if dtype is None else dtype
            target_device = ref.device if device is None else device
            x = torch.zeros_like(ref, dtype=target_dtype, device=target_device)
            rot_dtype = other.rotation.dtype if isinstance(other, D16ComplexTensor) else torch.int32
            mask = torch.full_like(ref, MASK_ZERO, dtype=rot_dtype, device=target_device)
            return cls(x, torch.zeros_like(x), mask)

        @classmethod
        @torch.no_grad()
        def random_polar(
            cls,
            shape: Sequence[int],
            std: float = 1.0,
            *,
            normal: bool = False,
            dtype: torch.dtype = torch.float32,
            device: Optional[Union[str, torch.device]] = None,
        ) -> "D16ComplexTensor":
            """Sample an isotropic disk or Gaussian directly in D16 polar coordinates."""
            sample = torch.rand(shape, dtype=dtype, device=device)
            if normal:
                radius = (-2 * sample.clamp_min(torch.finfo(sample.dtype).tiny).log()).sqrt() * std
            else:
                radius = sample.sqrt() * (2 * std)
            angle = torch.rand_like(sample) * (math.pi / 8)
            sector = torch.randint(16, sample.shape, device=sample.device)
            ux, uy = _unit_wedge(angle)
            return cls(*d16_reduced_u16(radius * ux, radius * uy, sector, radius == 0))

        @classmethod
        def from_phase(cls, phase: torch.Tensor) -> "D16ComplexTensor":
            """Construct unit rotors from real floating-point radians in the input dtype and device."""
            if not phase.is_floating_point():
                raise TypeError("phase must be a real floating-point tensor in radians")
            return cls(*_FromPhase.apply(phase))

        @classmethod
        def from_cayley(cls, tangent: torch.Tensor) -> "D16ComplexTensor":
            """Construct canonical unit rotors via rational Cayley map (1 - t^2 + 2it) / (1 + t^2)."""
            if not tangent.is_floating_point():
                raise TypeError("tangent must be a real floating-point tensor")
            x, y, mask = _FromCayley.apply(tangent.double())
            return cls(x.to(tangent.dtype), y.to(tangent.dtype), mask)

        @classmethod
        def from_real(cls, value: Union[float, int, torch.Tensor]) -> "D16ComplexTensor":
            if not isinstance(value, torch.Tensor):
                value = torch.tensor(value)
            return _from_real(value)

        @classmethod
        def pack(cls, real: torch.Tensor, imag: torch.Tensor) -> "D16ComplexTensor":
            """Pack Cartesian real and imaginary float tensors [float, float] into a D16ComplexTensor."""
            return cls(*_PackComplex.apply(real, imag))

        @classmethod
        def from_xy(
            cls,
            logic: torch.Tensor,
            emotion: torch.Tensor,
            eps: Union[float, torch.Tensor, str] = 0.0,
            rel: float = 0.25,
        ) -> "D16ComplexTensor":
            x, y, m = d16_from_xy_u16(logic, emotion, eps=eps, rel=rel)
            return cls(x, y, m)

        @classmethod
        def make(cls, x: torch.Tensor, y: torch.Tensor, rotation: torch.Tensor) -> "D16ComplexTensor":
            rx, ry, rm = d16_make_u16(x, y, rotation)
            return cls(rx, ry, rm)

        @classmethod
        def from_local_tangent(
            cls,
            grad_x: torch.Tensor,
            grad_y: torch.Tensor,
            chart_owner: "D16ComplexTensor",
        ) -> "D16ComplexTensor":
            """Construct a canonical D16ComplexTensor from a signed local tangent (grad_x, grad_y) in chart_owner's chart."""
            lx, ly, lrot = d16_from_xy_u16(grad_x, grad_y)
            turns, reflected = _chart_parameters(chart_owner.rotation)
            rot = _compose_chart_mask(lrot, turns, reflected)
            is_z = (lrot == MASK_ZERO) | ((lx == 0) & (ly == 0))
            is_nan = (lrot == MASK_NAN) | chart_owner.is_nan()
            rot = torch.where(is_z, torch.full_like(rot, MASK_ZERO), rot)
            rot = torch.where(is_nan, torch.full_like(rot, MASK_NAN), rot)
            return cls(lx.masked_fill(is_nan, 0.0), ly.masked_fill(is_nan, 0.0), rot)

        # --- Basic Properties & Tensor Utilities ---

        @property
        def shape(self) -> torch.Size:
            return self.x.shape

        @property
        def ndim(self) -> int:
            return self.x.ndim

        @property
        def dtype(self) -> torch.dtype:
            return self.x.dtype

        @property
        def device(self) -> torch.device:
            return self.x.device

        def numel(self) -> int:
            return self.x.numel()

        def is_zero(self) -> torch.Tensor:
            return self.rotation == MASK_ZERO

        def is_nan(self) -> torch.Tensor:
            return self.rotation == MASK_NAN

        def is_negative_real(self) -> torch.Tensor:
            return self.rotation == REAL_NEGATIVE

        def state(self) -> torch.Tensor:
            return state_u16(self.rotation)

        def norm_squared(self) -> torch.Tensor:
            return self.x * self.x + self.y * self.y

        def rms_normalize(self, eps: float = 1e-6) -> "D16ComplexTensor":
            """Normalize wedge radius across the last dimension (preserving sector masks and NaN propagation)."""
            calc_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
            hs = self.to(calc_dtype)
            mean_square = hs.norm_squared().mean(dim=-1, keepdim=True)
            undefined = self.is_nan().any(dim=-1, keepdim=True)
            inv_rms = (mean_square + eps).rsqrt().masked_fill(undefined, float("nan"))
            return _scale_wedge(hs, inv_rms).to(self.dtype)

        def norm_squared_d16(self) -> "D16ComplexTensor":
            ns = self.norm_squared().masked_fill(self.is_nan(), float("nan"))
            return _from_real(ns)

        def to_xy(self) -> Tuple[torch.Tensor, torch.Tensor]:
            return d16_to_xy_u16(self.x, self.y, self.rotation)

        def unpack(self) -> Tuple[torch.Tensor, torch.Tensor]:
            return _from_chart(self.x, self.y, self.rotation)

        def to(self, *args, **kwargs) -> "D16ComplexTensor":
            nx = self.x.to(*args, **kwargs)
            ny = self.y.to(*args, **kwargs)
            nrot = self.rotation.to(device=nx.device)
            undefined = (nrot == MASK_NAN) | ~torch.isfinite(nx) | ~torch.isfinite(ny)
            return D16ComplexTensor(
                nx.masked_fill(undefined, 0.0),
                ny.masked_fill(undefined, 0.0),
                nrot.masked_fill(undefined, MASK_NAN),
            )

        def cpu(self, memory_format: torch.memory_format = torch.preserve_format) -> "D16ComplexTensor":
            """Move D16ComplexTensor coordinates and rotation mask to CPU memory."""
            return D16ComplexTensor(
                self.x.cpu(memory_format=memory_format),
                self.y.cpu(memory_format=memory_format),
                self.rotation.cpu(memory_format=memory_format),
            )

        def cuda(
            self,
            device: Optional[Union[int, str, torch.device]] = None,
            non_blocking: bool = False,
            memory_format: torch.memory_format = torch.preserve_format,
        ) -> "D16ComplexTensor":
            """Move D16ComplexTensor coordinates and rotation mask to CUDA memory."""
            return D16ComplexTensor(
                self.x.cuda(device=device, non_blocking=non_blocking, memory_format=memory_format),
                self.y.cuda(device=device, non_blocking=non_blocking, memory_format=memory_format),
                self.rotation.cuda(device=device, non_blocking=non_blocking, memory_format=memory_format),
            )

        def round_to_dtype(self, dtype: torch.dtype) -> "D16ComplexTensor":
            if self.dtype == dtype:
                return self
            nx, ny = self.x.to(dtype), self.y.to(dtype)
            undefined = self.is_nan() | ~torch.isfinite(nx) | ~torch.isfinite(ny)
            return D16ComplexTensor(
                *_d16_make_unchecked(
                    nx.masked_fill(undefined, 0.0),
                    ny.masked_fill(undefined, 0.0),
                    self.rotation.masked_fill(undefined, MASK_NAN),
                )
            )

        def clone(self) -> "D16ComplexTensor":
            return D16ComplexTensor(self.x.clone(), self.y.clone(), self.rotation.clone())

        @torch.no_grad()
        def storage_copy(
            self, *, device: Optional[Union[str, torch.device]] = None, dtype: Optional[torch.dtype] = None,
        ) -> "D16ComplexTensor":
            """Make an independent, contiguous value for a parameter or optimizer state."""
            rotation = self.rotation
            _valid_rot_dtypes = (torch.int32, torch.int64) + ((torch.uint16,) if hasattr(torch, 'uint16') else ())
            if rotation.dtype not in _valid_rot_dtypes:
                raise ValueError("D16 storage requires a uint16, int32 or int64 sector mask")
            if rotation.dtype != getattr(torch, 'uint16', None) and not rotation.is_meta and rotation.numel():
                low, high = torch.aminmax(rotation)
                if low.item() < 0 or high.item() > MASK_ZERO:
                    raise ValueError("D16 sector mask is outside the unsigned 16-bit range")
            options = dict(device=device, copy=True, memory_format=torch.contiguous_format)
            target_dtype = self.dtype if dtype is None else dtype
            return D16ComplexTensor(
                self.x.to(dtype=target_dtype, **options),
                self.y.to(dtype=target_dtype, **options),
                rotation.to(dtype=torch.int32, **options),
            )

        def detach(self) -> "D16ComplexTensor":
            return D16ComplexTensor(self.x.detach(), self.y.detach(), self.rotation.detach())

        def __getitem__(self, index) -> "D16ComplexTensor":
            return D16ComplexTensor(self.x[index], self.y[index], self.rotation[index])

        def copy_slice_(self, index, value: "D16ComplexTensor") -> "D16ComplexTensor":
            if 0 in self.x.stride():
                self.x = self.x.clone()
            if 0 in self.y.stride():
                self.y = self.y.clone()
            if 0 in self.rotation.stride():
                self.rotation = self.rotation.clone()
            self.x[index].copy_(value.x)
            self.y[index].copy_(value.y)
            self.rotation[index].copy_(value.rotation)
            return self

        def transpose(self, dim0: int, dim1: int) -> "D16ComplexTensor":
            return D16ComplexTensor(
                self.x.transpose(dim0, dim1),
                self.y.transpose(dim0, dim1),
                self.rotation.transpose(dim0, dim1),
            )

        def map_tensors(self, op: Callable[[torch.Tensor], torch.Tensor]) -> "D16ComplexTensor":
            return D16ComplexTensor(op(self.x), op(self.y), op(self.rotation))

        def record_stream(self, stream: torch.cuda.Stream) -> None:
            """Keep the D16 storage alive until work on this CUDA stream completes."""
            self.x.record_stream(stream)
            self.y.record_stream(stream)
            self.rotation.record_stream(stream)

        def split(self, split_size: int, dim: int = 0) -> Tuple["D16ComplexTensor", ...]:
            return tuple(
                D16ComplexTensor(tx, ty, tr)
                for tx, ty, tr in zip(
                    self.x.split(split_size, dim=dim),
                    self.y.split(split_size, dim=dim),
                    self.rotation.split(split_size, dim=dim),
                )
            )

        @staticmethod
        def cat(tensors: Sequence["D16ComplexTensor"], dim: int = 0) -> "D16ComplexTensor":
            return D16ComplexTensor(
                torch.cat([t.x for t in tensors], dim=dim),
                torch.cat([t.y for t in tensors], dim=dim),
                torch.cat([t.rotation for t in tensors], dim=dim),
            )

        def to_indifferent_where(self, cond: torch.Tensor) -> "D16ComplexTensor":
            z_x = torch.where(cond, torch.zeros_like(self.x), self.x)
            z_y = torch.where(cond, torch.zeros_like(self.y), self.y)
            z_m = torch.where(cond, torch.full_like(self.rotation, MASK_ZERO), self.rotation)
            return D16ComplexTensor(z_x, z_y, z_m)

        @torch.no_grad()
        def rms_statistics(self, dim: Optional[Union[int, Tuple[int, ...]]] = None) -> _RMSStatistics:
            """Scaled sum of squared radii per reduction group, mergeable over disjoint tiles."""
            if self.numel() == 0:
                zero = self.x.sum(dim=dim, keepdim=True, dtype=torch.float64)
                return _RMSStatistics(zero, zero, 0)
            # x bounds both coordinates in the canonical wedge. Keep the true zero
            # scale for merging all-zero tiles with arbitrarily small nonzero tiles.
            scale = self.x.amax(dim=dim, keepdim=True).double()
            divisor = scale.masked_fill(scale == 0, 1.0)
            radii_sq = (self.x.double() / divisor).square_()
            y = self.y.double() / divisor
            radii_sq.addcmul_(y, y)
            return _RMSStatistics(scale, radii_sq.sum(dim=dim, keepdim=True), self.numel() // scale.numel())

        def apply_Manifold_Threshold_L1(
            self,
            eps: Union[float, torch.Tensor, str] = 0.0,
            *,
            rel: float = 0.25,
            dim: Optional[Union[int, Tuple[int, ...]]] = -1,
            statistics: Optional[_RMSStatistics] = None,
        ) -> "D16ComplexTensor":
            """Apply an L1 cutoff. For 'auto', tiles may share their parent's RMS statistics."""
            if isinstance(eps, str):
                if eps != "auto":
                    raise ValueError(f"Unknown manifold threshold mode: {eps!r}")
                if rel <= 0.0:
                    return self
                if statistics is None:
                    statistics = self.rms_statistics(dim)
                divisor = statistics.scale.masked_fill(statistics.scale == 0, 1.0)
                x, y = self.x.double() / divisor, self.y.double() / divisor
                threshold = (statistics.scaled_sum_squares / max(statistics.count, 1)).sqrt() * rel
            else:
                if isinstance(eps, (int, float)) and eps <= 0.0:
                    return self
                calc_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
                x, y = self.x.to(calc_dtype), self.y.to(calc_dtype)
                threshold = float(eps) if isinstance(eps, (int, float)) else eps

            turns, _ = _chart_parameters(self.rotation)
            l1 = torch.where((turns & 1) != 0, x * SQRT2, x + y)
            return self.to_indifferent_where((l1 <= threshold) & ~self.is_nan())

        # --- Dihedral & Algebraic Operations (Autograd-Enabled) ---

        def apply_group_op(self, op_id: int) -> "D16ComplexTensor":
            return D16ComplexTensor(self.x, self.y, apply_group_op_u16(self.rotation, op_id))

        def conjugate(self) -> "D16ComplexTensor":
            return self.apply_group_op(8)

        def negate(self) -> "D16ComplexTensor":
            return self.apply_group_op(4)

        def scale(self, factor: Union[float, int, torch.Tensor]) -> "D16ComplexTensor":
            return _scale_wedge(self, factor)

        def add(self, other: "D16ComplexTensor") -> "D16ComplexTensor":
            if not isinstance(other, D16ComplexTensor):
                return NotImplemented
            return D16ComplexTensor(*_AddComplex.apply(self.x, self.y, self.rotation, other.x, other.y, other.rotation))

        def multiply(self, other: Union["D16ComplexTensor", float, int, torch.Tensor]) -> "D16ComplexTensor":
            if isinstance(other, D16ComplexTensor):
                return D16ComplexTensor(
                    *_MultiplyComplex.apply(self.x, self.y, self.rotation, other.x, other.y, other.rotation)
                )
            if isinstance(other, (int, float, torch.Tensor)):
                return _scale_wedge(self, other)
            return NotImplemented

        def square(self) -> "D16ComplexTensor":
            return self.multiply(self)

        def radial_squash(self) -> "D16ComplexTensor":
            """Compress the wedge radius by a positive scale while preserving its orientation."""
            calc_dtype = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
            x = self.x.to(calc_dtype)
            y = self.y.to(calc_dtype)
            r = (x.square() + y.square() + 1e-12).sqrt() - 1e-6
            factor = 1.0 / (1.0 + r)
            return _scale_wedge(self, factor.to(self.dtype))

        def activate(
            self,
            mode: Union[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
        ) -> "D16ComplexTensor":
            """Apply a wedge-native non-linearity purely over (x, y) in [0°, 22.5°].

            - 'sum'    : scales `self` by (x + y) / (1 + r).
            - 'rel'    : scales `self` by the wedge ratio y / (x + eps) in [0, sqrt(2) - 1].
            """
            calc_dtype = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
            x = self.x.to(calc_dtype)
            y = self.y.to(calc_dtype)
            if callable(mode):
                factor = mode(x, y)
            elif mode == "sum":
                r = (x.square() + y.square() + 1e-12).sqrt() - 1e-6
                factor = (x + y) / (1.0 + r)
            elif mode == "rel":
                factor = y / (x + 1e-6)
            else:
                raise ValueError(f"Unknown D16 activation mode: {mode!r}")
            return _scale_wedge(self, factor.to(self.dtype))

        def __add__(self, other: "D16ComplexTensor") -> "D16ComplexTensor":
            return self.add(other)

        def __sub__(self, other: "D16ComplexTensor") -> "D16ComplexTensor":
            if not isinstance(other, D16ComplexTensor):
                return NotImplemented
            return self.add(other.negate())

        def __mul__(self, other: Union["D16ComplexTensor", float, int, torch.Tensor]) -> "D16ComplexTensor":
            return self.multiply(other)

        def __rmul__(self, other: Union[float, int, torch.Tensor]) -> "D16ComplexTensor":
            if isinstance(other, (int, float, torch.Tensor)):
                return _scale_wedge(self, other)
            return NotImplemented

        def __neg__(self) -> "D16ComplexTensor":
            return self.negate()

        def matmul(self, other: "D16ComplexTensor") -> "D16ComplexTensor":
            """Complex matrix multiplication (@) encapsulated inside D16ComplexTensor."""
            if not isinstance(other, D16ComplexTensor):
                return NotImplemented
            dtype = torch.promote_types(self.dtype, other.dtype)
            calc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            ar, ai = self.to(calc_dtype).unpack()
            br, bi = other.to(calc_dtype).unpack()
            with torch.autocast(device_type=self.device.type, enabled=False):
                out_re = ar @ br - ai @ bi
                out_im = ar @ bi + ai @ br
            out = D16ComplexTensor.pack(out_re, out_im).to(dtype)
            a_nan = self.is_nan().unsqueeze(0) if self.ndim == 1 else self.is_nan()
            b_nan = other.is_nan().unsqueeze(1) if other.ndim == 1 else other.is_nan()
            undefined = a_nan.any(dim=-1, keepdim=True) | b_nan.any(dim=-2, keepdim=True)
            if self.ndim == 1:
                undefined = undefined.squeeze(-2)
            if other.ndim == 1:
                undefined = undefined.squeeze(-1)
            out = D16ComplexTensor(
                out.x.masked_fill(undefined, 0.0),
                out.y.masked_fill(undefined, 0.0),
                out.rotation.masked_fill(undefined, MASK_NAN),
            )            
            return out

        def __matmul__(self, other: "D16ComplexTensor") -> "D16ComplexTensor":
            return self.matmul(other)


        # --- Rotation-Free Wedge Signal & Softmax Operations (Using only x, y in [0°, 22.5°]) ---

        def wedge_strength(
            self,
            allowed: Optional[torch.Tensor] = None,
            *,
            eps: Union[float, torch.Tensor, str] = 0.0,
            rel: float = 0.25,
        ) -> torch.Tensor:
            """Compute rotation-free signal strength from wedge coordinates (x, y) with weak-signal cutoff."""
            dtype = torch.float32 if self.dtype in (torch.float16, torch.bfloat16) else self.dtype
            x, y = self.x.to(dtype), self.y.to(dtype)
            undefined = self.is_nan()
            active = ~undefined if allowed is None else (allowed & ~undefined)
            strength = (x.square() + y.square() + 1e-12).sqrt() - 1e-6

            if isinstance(eps, str):
                if eps != "auto":
                    raise ValueError(f"Unknown wedge threshold mode: {eps!r}")
                if rel > 0.0:
                    sq = torch.where(active, x.square() + y.square(), 0.0)
                    denom = active.sum(dim=-1, keepdim=True).clamp_min(1)
                    rms = (sq.sum(dim=-1, keepdim=True) / denom).sqrt()
                    thresh = rms * rel
                    strength = torch.where(strength <= thresh, torch.zeros_like(strength), strength)
            elif isinstance(eps, (int, float)):
                if eps > 0.0:
                    strength = torch.where(strength <= float(eps), torch.zeros_like(strength), strength)
            else:
                strength = torch.where(strength <= eps, torch.zeros_like(strength), strength)

            return strength.masked_fill(undefined, float("nan"))

        def born_log_probabilities(
            self, temperature: float = 1.0, allowed: Optional[torch.Tensor] = None, *,
            eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            amplitude_power: int = 1,
        ) -> torch.Tensor:
            """Log normalized |z|^(2*amplitude_power/T). Absent mass is -inf; an allowed Undefined invalidates its row."""
            if not 0.0 < temperature < math.inf:
                raise ValueError("Born temperature must be positive and finite")
            if amplitude_power <= 0:
                raise ValueError("Born amplitude_power must be positive")
            dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
            x, y = self.x.to(dtype), self.y.to(dtype)
            if x.shape[-1] == 0:
                return x
            undefined = self.is_nan()
            active = ~undefined
            if allowed is not None:
                active = active & allowed
                undefined = undefined & allowed

            # In a valid wedge x is the larger coordinate. Avoid squaring either
            # coordinate before scaling, even for amplitudes many decades apart.
            positive = active & (x > 0)
            safe_x = x.masked_fill(~positive, 1)
            ratio = y.masked_fill(~positive, 0) / safe_x
            raw_log_power = 2 * safe_x.log() + torch.log1p(ratio.square())
            if amplitude_power != 1:
                raw_log_power = raw_log_power * amplitude_power
            log_power = raw_log_power.masked_fill(~positive, -torch.inf)

            if isinstance(eps, str):
                if eps != "auto":
                    raise ValueError(f"Unknown Born threshold mode: {eps!r}")
                if rel > 0:
                    with torch.no_grad():
                        count = active.sum(-1, keepdim=True).clamp_min(1)
                        log_cut = torch.logsumexp(log_power, -1, keepdim=True) - count.to(dtype).log() + 2 * math.log(rel)
                    log_power = log_power.masked_fill(log_power <= log_cut, -torch.inf)
            elif isinstance(eps, torch.Tensor) or eps > 0:
                cutoff = torch.as_tensor(eps, device=self.device, dtype=dtype).clamp_min(0)
                log_power = log_power.masked_fill(log_power <= 2 * cutoff.log(), -torch.inf)

            # A row with no mass must have a well-defined backward pass in masked attention.
            peak = log_power.detach().amax(-1, keepdim=True)
            shifted = (log_power - peak.masked_fill(~torch.isfinite(peak), 0)) / temperature
            log_total = shifted.exp().sum(-1, keepdim=True).clamp_min(1).log()
            return (shifted - log_total).masked_fill(undefined.any(-1, keepdim=True), torch.nan)

        def wedge_born(
            self, allowed: Optional[torch.Tensor] = None, *,
            eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            zero_policy: str = "zero", temperature: float = 1.0,
            amplitude_power: int = 1,
        ) -> "D16ComplexTensor":
            """Born weights. A zero-mass attention row returns Indifferent by default."""
            if zero_policy not in ("zero", "uniform"):
                raise ValueError(f"Unknown zero policy: {zero_policy!r}")
            log_p = self.born_log_probabilities(
                temperature, allowed, eps=eps, rel=rel, amplitude_power=amplitude_power
            )
            undefined = log_p.isnan()
            p = log_p.masked_fill(undefined, -torch.inf).exp()
            if zero_policy == "uniform":
                active = ~self.is_nan()
                if allowed is not None:
                    active = active & allowed
                uniform = active.to(p.dtype) / active.sum(-1, keepdim=True).clamp_min(1)
                p = torch.where(torch.isneginf(log_p).all(-1, keepdim=True), uniform, p)
            return _real_magnitude(p.to(self.dtype), torch.zeros_like(undefined), undefined)

        def born_argmax(
            self, *, eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            amplitude_power: int = 1,
        ) -> torch.Tensor:
            log_p = self.born_log_probabilities(eps=eps, rel=rel, amplitude_power=amplitude_power)
            best, address = log_p.max(-1, keepdim=True)
            if not bool(best.isfinite().all()):
                raise ValueError("Token readout has undefined or zero total Born intensity")
            return address

        def born_sampling_probabilities(
            self, temperature: float = 1.0, *, eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            amplitude_power: int = 1,
        ) -> "D16ComplexTensor":
            """Token probabilities in at least float32. A categorical draw requires positive total mass."""
            logits = self.to(torch.float32) if self.dtype in (torch.float16, torch.bfloat16) else self
            p = logits.wedge_born(eps=eps, rel=rel, temperature=temperature, amplitude_power=amplitude_power)
            if bool((p.is_nan().any(-1) | (p.x.sum(-1) == 0)).any()):
                raise ValueError("Token readout has undefined or zero total Born intensity")
            return p

        def _born_target_nll(
            self, targets: torch.Tensor, temperature: float, eps: Union[float, torch.Tensor, str], rel: float,
            amplitude_power: int = 1,
        ) -> torch.Tensor:
            log_p = self.born_log_probabilities(
                temperature, eps=eps, rel=rel, amplitude_power=amplitude_power
            )
            valid = targets != -100
            indices = targets.masked_fill(~valid, 0).unsqueeze(-1)
            loss = -log_p.gather(-1, indices).squeeze(-1)
            return loss.masked_fill(~valid, 0).sum() / valid.sum()

        @torch.no_grad()
        def born_sampling_nll(
            self, targets: torch.Tensor, temperature: float = 1.0, *,
            eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            amplitude_power: int = 1,
        ) -> torch.Tensor:
            """Negative log Born probability. A target with zero intensity has infinite NLL."""
            return self._born_target_nll(targets, temperature, eps, rel, amplitude_power)

        def born_cross_entropy(
            self, targets: torch.Tensor, *, eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
            amplitude_power: int = 1,
        ) -> "D16ComplexTensor":
            """Exact Born target loss. Nonfinite losses have D16 state Undefined."""
            return _from_real(self._born_target_nll(targets, 1.0, eps, rel, amplitude_power))

        def wedge_softmax(
            self,
            allowed: Optional[torch.Tensor] = None,
            *,
            eps: Union[float, torch.Tensor, str] = 0.0,
            rel: float = 0.25,
        ) -> "D16ComplexTensor":
            """Normalize rotation-free wedge signal strength (x, y) and cut off sub-threshold noise to zero."""
            if self.shape[-1] == 0:
                return self
            undefined = self.is_nan()
            strength = self.wedge_strength(allowed, eps=eps, rel=rel)
            active = ~undefined if allowed is None else (allowed & ~undefined)
            if allowed is not None:
                undefined = undefined & allowed

            has_cutoff = (
                (isinstance(eps, str) and eps == "auto" and rel > 0.0) 
                or (isinstance(eps, (int, float)) and eps > 0.0)
                or isinstance(eps, torch.Tensor)
            ) 
            if has_cutoff:
                above_cutoff = active & (strength > 0.0)
                has_survivor = above_cutoff.any(dim=-1, keepdim=True)
                eff_active = torch.where(has_survivor, above_cutoff, active)
            else:
                eff_active = active

            masked_strength = torch.where(eff_active, strength, -float("inf"))
            max_val = masked_strength.amax(dim=-1, keepdim=True)
            max_val = torch.where(torch.isfinite(max_val), max_val, 0.0)
            shifted = torch.where(eff_active, strength - max_val, -float("inf"))
            terms = shifted.exp()
            probabilities = (terms / terms.sum(dim=-1, keepdim=True).clamp_min(1.0)).to(self.dtype)
            return _real_magnitude(probabilities, torch.zeros_like(undefined), undefined.any(dim=-1, keepdim=True))

        def wedge_argmax(
            self,
            *,
            eps: Union[float, torch.Tensor, str] = 0.0,
            rel: float = 0.25,
        ) -> torch.Tensor:
            """Return the index of the strongest wedge signal (x, y) without consulting rotation."""
            undefined = self.is_nan()
            strength = self.wedge_strength(eps=eps, rel=rel)
            max_val, address = strength.masked_fill(undefined, -float("inf")).max(dim=-1, keepdim=True)
            if bool((~max_val.isfinite()).any()):
                raise ValueError("Cannot select a token from undefined logits")
            return address

        def sampling_probabilities(
            self, temperature: float = 1.0, *, eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25
        ) -> "D16ComplexTensor":
            """Return the distribution used to sample the next token."""
            scaled = self.to(torch.float32) * (1.0 / max(temperature, 1e-5))
            return scaled.wedge_softmax(eps=eps, rel=rel)

        @torch.no_grad()
        def sampling_nll(
            self, targets: torch.Tensor, temperature: float = 1.0, *,
            eps: Union[float, torch.Tensor, str] = 0.0, rel: float = 0.25,
        ) -> torch.Tensor:
            """Mean sampling NLL. Ignored targets (-100) do not contribute; zero probability gives +inf."""
            probabilities = self.sampling_probabilities(temperature, eps=eps, rel=rel)
            valid = targets != -100
            indices = targets.masked_fill(~valid, 0).unsqueeze(-1)
            selected = probabilities.map_tensors(lambda t: t.gather(-1, indices).squeeze(-1))
            p = selected.x.to(torch.float64).masked_fill(selected.is_nan(), float("nan"))
            return (-p.log()).masked_fill(~valid, 0.0).sum() / valid.sum()

        def wedge_cross_entropy(
            self,
            targets: torch.Tensor,
            *,
            eps: Union[float, torch.Tensor, str] = 0.0,
            rel: float = 0.25,
        ) -> "D16ComplexTensor":
            """Training loss that keeps the target active so weak signals receive a gradient."""
            undefined = self.is_nan()
            active = ~undefined
            valid = targets != -100
            addresses = targets.masked_fill(~valid, 0).unsqueeze(-1)
            target_mask = torch.zeros_like(active).scatter_(-1, addresses, valid.unsqueeze(-1))

            # Сырой сигнал (без отсечки) сохраняет градиент даже для слабой цели ниже порога:
            raw_strength = self.wedge_strength(eps=0.0, rel=0.0)
            cut_strength = self.wedge_strength(eps=eps, rel=rel)

            has_cutoff = (
                (isinstance(eps, str) and eps == "auto" and rel > 0.0)
                or (isinstance(eps, (int, float)) and eps > 0.0)
                or isinstance(eps, torch.Tensor)
            )
            if has_cutoff:
                above_cutoff = active & (cut_strength > 0.0)
                has_survivor = above_cutoff.any(dim=-1, keepdim=True)
                eff_active = torch.where(has_survivor, above_cutoff, active)
                eff_strength = torch.where(target_mask | ~has_survivor, raw_strength, cut_strength)
            else:
                eff_active = active
                eff_strength = raw_strength

            # Целевой токен всегда участвует со своим живым сигналом raw_strength и живым градиентом:
            eff_active = eff_active | (target_mask & active)            
            selected = raw_strength.gather(-1, addresses).squeeze(-1)

            masked_strength = torch.where(eff_active, eff_strength, -float("inf"))
            max_val = masked_strength.amax(dim=-1, keepdim=True)
            max_val = torch.where(torch.isfinite(max_val), max_val, 0.0)
            shifted = torch.where(eff_active, eff_strength - max_val, -float("inf"))
            terms = shifted.exp()
            losses = (terms.sum(dim=-1).clamp_min(1e-12).log() + max_val.squeeze(-1)) - selected
            mean = (losses.masked_fill(~valid, 0.0).sum() / valid.sum()).masked_fill(
                (undefined.any(dim=-1) & valid).any(), float("nan")
            )
            return _from_real(mean)

        def __repr__(self) -> str:
            return f"D16ComplexTensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"


__all__ = [
    "SQRT2",
    "INV_SQRT2",
    "TAN_PI_8",
    "EPS_BOUND",
    "MASK_ZERO",
    "MASK_NAN",
    "REAL_POSITIVE",
    "REAL_NEGATIVE",
    "STATE_INDIFFERENT",
    "STATE_UNDEFINED",
    "STATE_LABELS",
    "rol",
    "ror",
    "reverse_bits",
    "bit_index",
    "is_one_hot",
    "even_anchor",
    "on_bisector",
    "above_bisector",
    "rotated_sum",
    "D16Complex",
    "rol_u16",
    "ror_u16",
    "reverse_bits_u16",
    "bit_index_u16",
    "is_one_hot_u16",
    "even_anchor_u16",
    "state_u16",
    "on_bisector_d16",
    "above_bisector_d16",
    "rotated_sum_d16",
    "d16_reduced_u16",
    "d16_make_u16",
    "d16_from_xy_u16",
    "d16_to_xy_u16",
    "d16_multiply_u16",
    "apply_group_op_u16",
    "D16ComplexTensor",
]
