"""Reward-consistent cost weights for the community analytical controller.

Appended after policies/deepfine.py. The base controller scores AHU candidates with
    fan_W + chiller_W + gas_cost_ratio * reheat_W + comfort_cost * sum_z (v_z + 2 v_z^2)
with gas_cost_ratio = 0.30 and comfort_cost = 65000 W/K, chosen by hand.

From the reward definition (setpoint_energy_carbon_regret.py with the shipped price and
carbon tables and max rates 320 kW electric / 820 kW gas), one watt of gas costs
0.48-0.53 of a watt of electricity in normalised reward over every hour and month of the
year, so the consistent ratio is ~0.5. A zone holding a share a_z/A of the occupants
loses 0.6 * (1/5 K) * a_z/A of normalised reward per kelvin outside the band, i.e.
226,700 * a_z/A W/K at 5.29e-7 reward per electric watt; with area as the occupancy proxy
the mean per-zone weight is 226,700 / n_zones W/K. `comfort_safety` scales that value
because the controller penalises a one-step *prediction*, not the realised deviation.
"""

ELECTRIC_REWARD_PER_W = 5.29e-7
COMFORT_REWARD_PER_K_BUILDING = 0.6 * 0.2  # productivity weight x (1 / 5 K)


class RewardConsistentPolicy(DeepFineLeanPolicy):
    name = "reward_consistent"
    DEFAULTS = dict(DeepFineLeanPolicy.DEFAULTS,
                    gas_cost_ratio=0.5,
                    comfort_safety=0.0,  # 0 keeps the base comfort_cost; >0 derives it from the reward
                    )

    def __init__(self, building_meta_data, action_spec=None, parameters=None):
        super().__init__(building_meta_data, action_spec, parameters)
        s = float(self.parameters["comfort_safety"])
        if s > 0.0:
            per_zone = COMFORT_REWARD_PER_K_BUILDING / ELECTRIC_REWARD_PER_W / max(self.n_zones, 1)
            self.parameters["comfort_cost"] = s * per_zone
