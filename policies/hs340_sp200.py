"""1-B.2 (policy 2026-11-19 14:50): pg-hs340 with the AHU static pressure held at 200 Pa while the group heats.

Heated zones keep their flow by opening the damper by sqrt(p/200) (capped at 1); zones at the damper floor
get less air (flow ~ damper * sqrt(p)), so less cold air into zones that are not heated and less fan power.
"""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("penguin_hs340_base", Path(__file__).with_name("penguin_hs340.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

TransferPolicy = _base.TransferPolicy


class HeatingSp200Policy(_base.WideHotStorageReservePolicy):
    name = "hs340_sp200"
    SP_HEAT_PA = 200.0
    HEAT_W = 10.0
    KEEP_SATURATED = False  # True: leave the pressure alone if a heated zone would need damper > 1

    def _choose_ahu(self, *args, **kwargs):
        choice = super()._choose_ahu(*args, **kwargs)
        p = float(choice.get("pressure", 0.0))
        reheat = np.asarray(choice.get("reheat", 0.0), dtype=float)
        if p <= self.SP_HEAT_PA + 0.5 or not np.any(reheat > self.HEAT_W):
            return choice
        damper = np.array(choice["damper"], dtype=float, copy=True).reshape(-1)
        if damper.size != np.size(reheat):
            return choice
        heated = reheat > self.HEAT_W
        want = damper * np.sqrt(p / self.SP_HEAT_PA)
        if self.KEEP_SATURATED and np.any(want[heated] > 1.0):
            return choice
        damper[heated] = np.minimum(1.0, want[heated])
        self.sp200_steps = getattr(self, "sp200_steps", 0) + 1
        choice = dict(choice)
        choice["pressure"] = self.SP_HEAT_PA
        choice["damper"] = damper
        return choice


class HeatingSp200KeepPolicy(HeatingSp200Policy):
    name = "hs340_sp200_keep"
    KEEP_SATURATED = True
