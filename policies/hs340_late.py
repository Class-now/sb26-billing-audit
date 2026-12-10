"""1-B.4 (policy 2026-11-19 14:50): pg-hs340 with a later/shorter start-up ramp (precondition_hours 1.0 -> 0.5 / 0.25).

Heat put in while the room is still cold costs less gas per unit (outside-air share is smaller), so start late,
short and at full flow.
"""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("penguin_hs340_base", Path(__file__).with_name("penguin_hs340.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

TransferPolicy = _base.TransferPolicy


class Late30Policy(_base.WideHotStorageReservePolicy):
    name = "hs340_late30"
    DEFAULTS = dict(_base.WideHotStorageReservePolicy.DEFAULTS, precondition_hours=0.5)


class Late15Policy(_base.WideHotStorageReservePolicy):
    name = "hs340_late15"
    DEFAULTS = dict(_base.WideHotStorageReservePolicy.DEFAULTS, precondition_hours=0.25)
