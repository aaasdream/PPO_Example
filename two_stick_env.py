"""
TwoStickWalker - 兩棒一關節物理環境 (MuJoCo)
============================================
結構:
    ====body==== (水平棒, 橫向)
         |
        [hip]  ← 繞 Y 軸的轉動關節
         |
        leg    (垂直棒, 向下觸地)
         ✦foot

任務: 學會讓這隻生物盡可能往 +X 方向走遠。

物理引擎: MuJoCo (DeepMind) — 有 Windows 預編譯 wheel
"""

import mujoco
import mujoco.viewer
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ── MuJoCo MJCF 模型：兩棒一關節 ──────────────────────────────────────────────
_MODEL_XML = """
<mujoco model="two_stick_walker">
  <compiler angle="radian"/>
  <option timestep="0.004166" gravity="0 0 -9.81" iterations="100"/>

  <default>
    <geom contype="1" conaffinity="1" condim="3"/>
    <joint armature="0.01"/>
  </default>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.55 0.65 0.55" rgb2="0.45 0.55 0.45"/>
    <material name="grid" texture="grid" texrepeat="5 5" texuniform="true"/>
  </asset>

  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="200 200 0.1" type="plane" material="grid"
          friction="1.2 0.05 0.01"/>

    <!-- 身體：橫向棒（橘紅色） -->
    <!-- 起始高度 0.59 m：讓腳剛好觸地 -->
    <body name="torso" pos="0 0 0.59">
      <freejoint name="root"/>
      <geom name="body" type="capsule" size="0.04"
            fromto="-0.25 0 0  0.25 0 0"
            mass="1.0" rgba="0.9 0.35 0.1 1"
            friction="0.5 0.05 0.01"/>

      <!-- 腿：垂直棒（藍色），透過 hip 關節連接 -->
      <body name="leg" pos="0 0 -0.05">
        <joint name="hip" type="hinge" axis="0 1 0"
               range="-1.6 1.6" damping="0.5"/>
        <!-- fromto: 從關節位置（0,0,0）往下 0.5 m；腳底 = 0.54-0.54 = 0 m ✓ -->
        <geom name="leg" type="capsule" size="0.04"
              fromto="0 0 0  0 0 -0.5"
              mass="0.5" rgba="0.15 0.4 0.95 1"
              friction="1.0 0.05 0.01"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- gear=20：輸出扭矩 = action × 20 N·m -->
    <motor name="hip" joint="hip" gear="20" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class TwoStickWalker(gym.Env):
    """
    兩棒一關節行走生物（MuJoCo 物理引擎）

    動作空間:  [hip_torque_normalized]  ∈ [-1, 1]
    觀測空間:  [x, z, sin_pitch, cos_pitch, vx, vz, wy, hip_angle, hip_vel]
    獎勵:      前進速度 − 控制消耗 − 關節角度超界懲罰
    結束條件:  倒地 / 後退 / 關節過度旋轉
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    MAX_STEPS      = 1000
    HEALTHY_Z_MIN  = 0.05   # 低於此高度 → 倒地
    JOINT_SOFT_LIM = 1.2    # rad，超過給懲罰
    JOINT_HARD_LIM = 1.6    # rad，超過強制結束

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_string(_MODEL_XML)
        self.data  = mujoco.MjData(self.model)

        self._init_qpos = self.data.qpos.copy()
        self._init_qvel = self.data.qvel.copy()
        self._viewer    = None
        self._renderer  = None
        self._step_count = 0

        # 觀測: [x, z, sin_pitch, cos_pitch, vx, vz, wy, hip_angle, hip_vel]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )
        # 動作: 歸一化扭矩
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

    # ──────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:] = self._init_qpos
        self.data.qvel[:] = self._init_qvel
        # 小幅隨機擾動，增加訓練多樣性
        rng = np.random.default_rng(seed)
        self.data.qpos[7] += rng.uniform(-0.15, 0.15)  # hip 初始角度

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        return self._get_obs(), {}

    # ──────────────────────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        qpos = self.data.qpos
        qvel = self.data.qvel

        x   = float(qpos[0])
        z   = float(qpos[2])
        vx  = float(qvel[0])
        vz  = float(qvel[2])
        wy  = float(qvel[4])   # 全局 Y 軸角速度（俯仰）

        hip_angle = float(qpos[7])
        hip_vel   = float(qvel[6])

        # 四元數 [qw, qx, qy, qz] → pitch (ZYX Euler)
        qw, qx, qy, qz = qpos[3], qpos[4], qpos[5], qpos[6]
        sinp  = float(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        pitch = float(np.arcsin(sinp))

        return np.array(
            [x, z, np.sin(pitch), np.cos(pitch),
             vx, vz, wy, hip_angle, hip_vel],
            dtype=np.float32,
        )

    # ──────────────────────────────────────────────────────
    def step(self, action):
        self.data.ctrl[0] = float(np.clip(action[0], -1.0, 1.0))

        # 4 個子步 → 控制頻率 ≈ 60 Hz
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        x  = float(obs[0])
        z  = float(obs[1])
        vx = float(obs[4])
        ha = float(obs[7])

        # ── 獎勵 ──────────────────────────────────────────
        ctrl_cost     = 0.001 * float(action[0]) ** 2
        angle_penalty = max(0.0, abs(ha) - self.JOINT_SOFT_LIM) * 2.0
        reward        = float(vx - ctrl_cost - angle_penalty)

        # ── 終止條件 ──────────────────────────────────────
        terminated = bool(
            z   < self.HEALTHY_Z_MIN
            or x < -3.0
            or abs(ha) > self.JOINT_HARD_LIM
        )
        self._step_count += 1
        truncated = bool(self._step_count >= self.MAX_STEPS)

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, {"x_position": x, "x_velocity": vx}

    # ──────────────────────────────────────────────────────
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(
                    self.model, self.data,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            if self._viewer.is_running():
                with self._viewer.lock():
                    # 鏡頭跟隨生物
                    self._viewer.cam.lookat[0] = float(self.data.qpos[0])
                    self._viewer.cam.lookat[1] = 0.0
                    self._viewer.cam.lookat[2] = 0.3
                    self._viewer.cam.distance  = 3.0
                    self._viewer.cam.elevation = -20
                    self._viewer.cam.azimuth   = 135
                self._viewer.sync()

        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    # ──────────────────────────────────────────────────────
    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
