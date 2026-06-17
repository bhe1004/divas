from dataclasses import dataclass

import numpy as np


@dataclass
class RobotState:
    qpos: np.ndarray
    qvel: np.ndarray

    def copy(self) -> "RobotState":
        return RobotState(self.qpos.copy(), self.qvel.copy())

