"""基于精确环境模型的量化 LQR 基线。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ContractValidationError


AC = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -0.717073170732, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 15.775609756098, 0.0],
    ],
    dtype=np.float64,
)
BC = np.array([[0.0], [0.975609756098], [0.0], [-1.463414634146]], dtype=np.float64)
AD = np.array(
    [
        [1.0, 0.02, 0.0, 0.0],
        [0.0, 1.0, -0.014341463415, 0.0],
        [0.0, 0.0, 1.0, 0.02],
        [0.0, 0.0, 0.315512195122, 1.0],
    ],
    dtype=np.float64,
)
BD = np.array([[0.0], [0.019512195122], [0.0], [-0.029268292683]], dtype=np.float64)


class QuantizedLQRController:
    """连续 LQR 控制量经符号量化为 CartPole 离散动作。"""

    def __init__(self, params: Mapping[str, Any]) -> None:
        self.params = _validate_params(params)
        self.ad = AD.copy()
        self.bd = BD.copy()
        self.q = np.diag(self.params["q_diagonal"]).astype(np.float64)
        self.r = np.diag(self.params["r_diagonal"]).astype(np.float64)
        from scipy.linalg import solve_discrete_are

        self.p = solve_discrete_are(self.ad, self.bd, self.q, self.r)
        self.k = compute_lqr_gain(self.ad, self.bd, self.p, self.r)
        self.controllability_rank = controllability_rank(self.ad, self.bd)
        self.dare_residual = dare_residual_frobenius(self.ad, self.bd, self.q, self.r, self.p)
        self.closed_loop_spectral_radius = float(
            max(abs(np.linalg.eigvals(self.ad - self.bd @ self.k)))
        )
        self._validate_numerics()

    def act(self, observation: Sequence[float], explore: bool = False) -> int:
        del explore
        u = self.continuous_control(observation)
        return int(u >= 0.0)

    def continuous_control(self, observation: Sequence[float]) -> float:
        state = _state_vector(observation)
        return float(-(self.k @ state.reshape(4, 1)).item())

    def diagnostics(self) -> Mapping[str, float | int]:
        """返回可控秩、DARE 残差和闭环特征值等验证量。"""

        return {
            "controllability_rank": int(self.controllability_rank),
            "dare_residual_frobenius": float(self.dare_residual),
            "closed_loop_spectral_radius": float(self.closed_loop_spectral_radius),
            "k_x": float(self.k[0, 0]),
            "k_x_dot": float(self.k[0, 1]),
            "k_theta": float(self.k[0, 2]),
            "k_theta_dot": float(self.k[0, 3]),
        }

    def _validate_numerics(self) -> None:
        if self.controllability_rank != self.params["required_controllability_rank"]:
            raise ContractValidationError("LQR 可控性秩不满足预注册要求")
        if self.dare_residual > self.params["dare_residual_frobenius_max"]:
            raise ContractValidationError("LQR DARE 残差超过预注册容差")
        if self.closed_loop_spectral_radius >= 1.0:
            raise ContractValidationError("LQR 闭环谱半径必须小于 1")
        reference = np.asarray(self.params["reference_gain"], dtype=np.float64).reshape(1, 4)
        if not np.allclose(
            self.k,
            reference,
            atol=self.params["reference_gain_absolute_tolerance"],
            rtol=0.0,
        ):
            raise ContractValidationError("LQR 重新计算的 K 与参考增益不一致")


def compute_lqr_gain(ad: np.ndarray, bd: np.ndarray, p: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.linalg.solve(bd.T @ p @ bd + r, bd.T @ p @ ad)


def controllability_rank(ad: np.ndarray, bd: np.ndarray) -> int:
    matrix = np.hstack([bd, ad @ bd, np.linalg.matrix_power(ad, 2) @ bd, np.linalg.matrix_power(ad, 3) @ bd])
    return int(np.linalg.matrix_rank(matrix))


def dare_residual_frobenius(
    ad: np.ndarray,
    bd: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    p: np.ndarray,
) -> float:
    residual = (
        ad.T @ p @ ad
        - p
        - ad.T @ p @ bd @ np.linalg.solve(bd.T @ p @ bd + r, bd.T @ p @ ad)
        + q
    )
    return float(np.linalg.norm(residual, ord="fro"))


def _validate_params(params: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "state_order",
        "linearization_point",
        "discretization",
        "time_step",
        "dare_solver",
        "q_diagonal",
        "r_diagonal",
        "action_mapping",
        "required_controllability_rank",
        "dare_residual_frobenius_max",
        "reference_gain",
        "reference_gain_absolute_tolerance",
    }
    if set(params) != required:
        raise ContractValidationError("LQR 参数字段集合不正确")
    result = {
        "state_order": tuple(params["state_order"]),
        "linearization_point": tuple(float(item) for item in params["linearization_point"]),
        "discretization": params["discretization"],
        "time_step": float(params["time_step"]),
        "dare_solver": params["dare_solver"],
        "q_diagonal": tuple(float(item) for item in params["q_diagonal"]),
        "r_diagonal": tuple(float(item) for item in params["r_diagonal"]),
        "action_mapping": params["action_mapping"],
        "required_controllability_rank": int(params["required_controllability_rank"]),
        "dare_residual_frobenius_max": float(params["dare_residual_frobenius_max"]),
        "reference_gain": tuple(float(item) for item in params["reference_gain"]),
        "reference_gain_absolute_tolerance": float(params["reference_gain_absolute_tolerance"]),
    }
    expected = {
        "state_order": ("x", "x_dot", "theta", "theta_dot"),
        "linearization_point": (0.0, 0.0, 0.0, 0.0),
        "discretization": "forward_euler",
        "time_step": 0.02,
        "dare_solver": "scipy.linalg.solve_discrete_are",
        "q_diagonal": (0.1736111111111111, 0.0, 22.797266319526, 0.0),
        "r_diagonal": (0.01,),
        "action_mapping": "int((-K @ state) >= 0)",
        "required_controllability_rank": 4,
        "dare_residual_frobenius_max": 1e-08,
        "reference_gain": (-3.61264698, -6.5591744, -68.49096996, -14.09735162),
        "reference_gain_absolute_tolerance": 1e-06,
    }
    for key, expected_value in expected.items():
        if result[key] != expected_value:
            raise ContractValidationError(f"LQR {key} 与预注册矩阵不一致")
    return result


def _state_vector(observation: Sequence[float]) -> np.ndarray:
    if len(observation) != 4:
        raise ContractValidationError("LQR observation 必须恰好包含 4 个元素")
    state = np.asarray([float(item) for item in observation], dtype=np.float64)
    if not np.all(np.isfinite(state)):
        raise ContractValidationError("LQR observation 必须全部为有限数")
    return state
