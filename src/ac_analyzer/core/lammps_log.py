"""Parsing utilities for LAMMPS log / slurm stdout files.

Two operations are needed across the project:

1.  Extract the PKA initial velocity ``(vx, vy, vz)`` that LAMMPS substituted
    into ``velocity g_pka set …``. This identifies which physical run a log
    came from (the PKA velocity is the unique fingerprint of a given seed +
    ``E_keV`` + script version combination).

2.  Extract the per-step ``(step, time_ps, dt_ps)`` table from every
    ``thermo_style custom step temp … dt time`` block. LAMMPS prints this
    table during the ballistic phase where the timestep is adaptive
    (``fix dt/reset``), so the only way to recover physical time is to read
    it back from the log.

The slurm ``stdout`` capture and the LAMMPS-written ``log.lammps`` file each
have partial information: the ``.lammps`` echoes the input script (useful
for the velocity substitution) but is sometimes truncated by SIGKILL,
whereas the ``slurm-….out`` is flushed line-by-line and usually has more of
the thermo table. Callers typically want both.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


# Header of the adaptive-timestep thermo block emitted by the project's
# ``pka_camorfo`` scripts. Any block whose header starts with these columns
# in this order is parsed.
_THERMO_HEADER_TOKENS = ("Step", "Temp", "c_Tactive", "c_ke_pka")
_THERMO_TAIL_TOKENS = ("Dt", "Time")

# Match a fully-substituted ``velocity g_pka set vx vy vz units box`` line.
# We deliberately reject lines containing ``$`` (un-substituted template).
_VEL_RE = re.compile(
    r"^\s*velocity\s+g_pka\s+set\s+"
    r"(?P<vx>[\-+]?\d+(?:\.\d*)?(?:[eE][\-+]?\d+)?)\s+"
    r"(?P<vy>[\-+]?\d+(?:\.\d*)?(?:[eE][\-+]?\d+)?)\s+"
    r"(?P<vz>[\-+]?\d+(?:\.\d*)?(?:[eE][\-+]?\d+)?)\s+units\s+box"
)


@dataclass
class StepTimeTable:
    """Sorted (step, time_ps, dt_ps) triples across all runs in a log."""
    step: np.ndarray        # int64
    time_ps: np.ndarray     # float64
    dt_ps: np.ndarray       # float64

    @property
    def step_max(self) -> int:
        return int(self.step[-1]) if self.step.size else -1

    @property
    def time_max_ps(self) -> float:
        return float(self.time_ps[-1]) if self.time_ps.size else float("nan")

    def time_at(self, step: int, extrapolate_dt_ps: Optional[float] = None) -> float:
        """Return the physical time at ``step``.

        Inside the covered range: linear interpolation.

        Beyond the covered range: linear extrapolation using
        ``extrapolate_dt_ps`` per simulation step. If left at ``None``, the
        last ``dt`` observed in the log is used — the project's ``dt/reset``
        schedule monotonically grows the timestep through the ballistic phase
        and is closer to 1e-4 ps than to 0.001 ps when typical runs end, so
        the last-observed ``dt`` is usually the best local estimate.
        """
        if self.step.size == 0:
            fallback = 0.001 if extrapolate_dt_ps is None else extrapolate_dt_ps
            return step * fallback
        if step <= self.step[0]:
            dt = self.dt_ps[0] if extrapolate_dt_ps is None else extrapolate_dt_ps
            return float(self.time_ps[0]) + (step - self.step[0]) * dt
        if step >= self.step[-1]:
            dt = self.dt_ps[-1] if extrapolate_dt_ps is None else extrapolate_dt_ps
            return float(self.time_ps[-1]) + (step - self.step[-1]) * dt
        return float(np.interp(step, self.step, self.time_ps))


def parse_pka_velocity(log_path: Path | str) -> Optional[tuple[float, float, float]]:
    """Return the (vx, vy, vz) the script wrote into ``velocity g_pka set``.

    The first numeric (non-template) match wins. ``None`` if the log has no
    fully substituted line (e.g. the run errored before reaching that point).
    """
    path = Path(log_path)
    with path.open("rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", errors="replace")
            if "$" in line:
                continue
            m = _VEL_RE.match(line)
            if m:
                return float(m["vx"]), float(m["vy"]), float(m["vz"])
    return None


def _is_thermo_header(tokens: list[str]) -> bool:
    if len(tokens) < len(_THERMO_HEADER_TOKENS) + len(_THERMO_TAIL_TOKENS):
        return False
    if tokens[: len(_THERMO_HEADER_TOKENS)] != list(_THERMO_HEADER_TOKENS):
        return False
    return tokens[-2:] == list(_THERMO_TAIL_TOKENS)


def parse_step_time(log_path: Path | str) -> StepTimeTable:
    """Extract every ``(step, time_ps, dt_ps)`` triple from a LAMMPS log.

    Scans every thermo block whose header matches
    ``Step Temp c_Tactive c_ke_pka ... Dt Time``. Blocks end at the next
    ``Loop time of`` summary line (or at EOF). Duplicate steps that LAMMPS
    sometimes prints across consecutive ``run`` commands are kept and then
    deduplicated by ``step`` at the end (first occurrence wins).
    """
    steps: list[int] = []
    times: list[float] = []
    dts: list[float] = []

    in_block = False
    path = Path(log_path)
    with path.open("rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", errors="replace")
            stripped = line.strip()

            if not in_block:
                if _is_thermo_header(stripped.split()):
                    in_block = True
                continue

            # End of the thermo block.
            if stripped.startswith("Loop time of") or stripped.startswith("ERROR"):
                in_block = False
                continue

            parts = stripped.split()
            # Expected order: step temp c_Tactive c_ke_pka pe ke etotal dt time
            if len(parts) < 9 or not parts[0].lstrip("-").isdigit():
                # Could be a blank line, warning, or different block — skip.
                # Many LAMMPS warnings appear mid-thermo, so we don't bail.
                continue
            try:
                step = int(parts[0])
                dt = float(parts[-2])
                t = float(parts[-1])
            except ValueError:
                continue
            steps.append(step)
            dts.append(dt)
            times.append(t)

    if not steps:
        return StepTimeTable(
            step=np.empty(0, dtype=np.int64),
            time_ps=np.empty(0, dtype=np.float64),
            dt_ps=np.empty(0, dtype=np.float64),
        )

    arr_step = np.asarray(steps, dtype=np.int64)
    arr_time = np.asarray(times, dtype=np.float64)
    arr_dt = np.asarray(dts, dtype=np.float64)

    # Deduplicate (some runs reprint the boundary step). Keep first.
    _, keep = np.unique(arr_step, return_index=True)
    keep.sort()
    arr_step = arr_step[keep]
    arr_time = arr_time[keep]
    arr_dt = arr_dt[keep]

    # Sort by step (already sorted in practice but enforce it).
    order = np.argsort(arr_step)
    return StepTimeTable(
        step=arr_step[order],
        time_ps=arr_time[order],
        dt_ps=arr_dt[order],
    )


def merge_step_time(*tables: StepTimeTable) -> StepTimeTable:
    """Merge several ``StepTimeTable`` (e.g. log.lammps + slurm.out) into one.

    Where a step appears in more than one source, the value with the *larger*
    time (i.e. the source that ran further) wins. This handles the common
    case where ``log.lammps`` is truncated but ``slurm-….out`` has the full
    capture.
    """
    if not tables:
        return StepTimeTable(
            step=np.empty(0, dtype=np.int64),
            time_ps=np.empty(0, dtype=np.float64),
            dt_ps=np.empty(0, dtype=np.float64),
        )
    all_step = np.concatenate([t.step for t in tables])
    all_time = np.concatenate([t.time_ps for t in tables])
    all_dt = np.concatenate([t.dt_ps for t in tables])
    if all_step.size == 0:
        return tables[0]

    # For each step, pick the largest time (= the source that covers more).
    order = np.lexsort((-all_time, all_step))
    all_step = all_step[order]
    all_time = all_time[order]
    all_dt = all_dt[order]
    _, keep = np.unique(all_step, return_index=True)
    keep.sort()
    return StepTimeTable(
        step=all_step[keep],
        time_ps=all_time[keep],
        dt_ps=all_dt[keep],
    )
