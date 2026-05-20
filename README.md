# PPO Example — 用強化學習訓練關節動物走路

用 **MuJoCo** 物理引擎 + **PPO**（Proximal Policy Optimization）訓練一隻「兩棒一關節」生物，
讓它從零開始學習往前走。

```
====body==== (水平棒，橘紅色)
     |
    [hip]  ← 唯一的關節（繞 Y 軸轉動）
     |
    leg    (垂直棒，藍色)
     ✦ foot
```

> 200 萬步訓練約 22 分鐘（CPU），最高獎勵可達 **1,500+**。

---

## 目錄結構

```
PPOPython/
├── two_stick_env.py   # Gymnasium 環境（物理 + 觀測 + 獎勵）
├── train.py           # PPO 訓練腳本
├── visualize.py       # 載入模型並視覺化觀看
├── requirements.txt   # 套件清單
└── models/            # 訓練後自動產生
    ├── best/          # 最佳模型
    ├── checkpoints/   # 定期存檔
    ├── final_model.zip
    └── vec_normalize.pkl
```

---

## 環境需求

| 項目 | 版本 |
|------|------|
| Python | 3.10 – 3.12 |
| MuJoCo | ≥ 3.2 |
| stable-baselines3 | ≥ 2.3 |
| gymnasium | ≥ 0.29 |
| PyTorch | ≥ 2.0 |

> **Windows 注意**：使用 Python 官方安裝版（非 msys64），MuJoCo 有預編譯 wheel 不需要 MSVC。

---

## 安裝

```bash
pip install -r requirements.txt
```

### 想用 CUDA 加速（可選，僅對 CNN 任務有顯著效益）

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

---

## 快速開始

### 1. 訓練

```bash
python train.py
```

自訂步數（預設 200 萬步）：

```bash
python train.py --timesteps 3000000
```

訓練時用 TensorBoard 監控曲線：

```bash
tensorboard --logdir tensorboard
```

### 2. 觀看訓練成果

```bash
python visualize.py
```

其他選項：

```bash
python visualize.py --episodes 5      # 只看 5 回合
python visualize.py --random          # 隨機動作（測試物理環境）
```

---

## 神經網路 I/O

### 輸入（觀測值，9 維）

| # | 名稱 | 說明 |
|---|------|------|
| 0 | `x` | 身體 X 位置 |
| 1 | `z` | 身體高度 |
| 2 | `sin_pitch` | 身體俯仰角 sin |
| 3 | `cos_pitch` | 身體俯仰角 cos |
| 4 | `vx` | X 方向速度 |
| 5 | `vz` | Z 方向速度 |
| 6 | `wy` | 身體角速度 |
| 7 | `hip_angle` | 髖關節角度 |
| 8 | `hip_vel` | 髖關節角速度 |

### 輸出（動作，1 維）

| # | 名稱 | 說明 |
|---|------|------|
| 0 | `torque` | 髖關節扭矩 `[-1, 1]`，乘以 gear=20 → 實際 ±20 N·m |

### 架構

```
輸入(9) → Linear(256) → ReLU → Linear(256) → ReLU
                                              ├→ Actor  → 動作(1)
                                              └→ Critic → 價值(1)
```

---

## 自訂動物：建立你自己的生物

### MJCF XML 基本概念

所有物理模型在 `two_stick_env.py` 的 `_MODEL_XML` 字串中定義，格式為 **MJCF（MuJoCo Modeling Language）**。

#### 幾何體（geom）種類

```xml
<geom type="capsule" size="半徑" fromto="起點 終點" rgba="R G B A"/>
<geom type="sphere"  size="半徑" pos="位置"/>
<geom type="box"     size="半X 半Y 半Z" pos="位置"/>
```

#### 關節（joint）種類

```xml
<!-- 單軸轉動（髖、膝、肘） -->
<joint name="hip" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="0.5"/>

<!-- 球關節（肩、臀，3 個自由度） -->
<joint name="shoulder" type="ball" range="0 1.57" damping="0.5"/>
```

#### 執行器（actuator）

```xml
<!-- 扭矩馬達 -->
<motor name="hip" joint="hip" gear="20" ctrllimited="true" ctrlrange="-1 1"/>
```

### 範例：三節蟲（body + thigh + shin，兩個關節）

在 `_MODEL_XML` 的 `<worldbody>` 裡：

```xml
<body name="torso" pos="0 0 0.8">
  <freejoint/>
  <geom type="capsule" size="0.05" fromto="-0.2 0 0  0.2 0 0" rgba="1 0.5 0 1"/>

  <body name="thigh" pos="0 0 -0.2">
    <joint name="hip" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.5"/>
    <geom type="capsule" size="0.04" fromto="0 0 0  0 0 -0.3" rgba="0.3 0.6 1 1"/>

    <body name="shin" pos="0 0 -0.3">
      <joint name="knee" type="hinge" axis="0 1 0" range="-1.5 0.1" damping="0.3"/>
      <geom type="capsule" size="0.03" fromto="0 0 0  0 0 -0.3" rgba="0.2 0.4 0.8 1"/>
    </body>
  </body>
</body>
```

加入對應的執行器：

```xml
<actuator>
  <motor name="hip"  joint="hip"  gear="20" ctrllimited="true" ctrlrange="-1 1"/>
  <motor name="knee" joint="knee" gear="15" ctrllimited="true" ctrlrange="-1 1"/>
</actuator>
```

> 記得同步更新 `observation_space`、`action_space`（維度改變）與 `step()` 中的觀測擷取。

### 推薦工具

| 工具 | 說明 | 連結 |
|------|------|------|
| **MuJoCo Simulate** | 官方 GUI，直接拖入 XML 預覽 | 安裝 MuJoCo 後執行 `simulate.exe` |
| **MuJoCo Menagerie** | DeepMind 官方動物範本庫（螞蟻、獵豹、人形...） | [github.com/google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) |
| **VS Code XML** | 語法高亮與自動補全 | VS Code Extension: `redhat.vscode-xml` |

---

## 訓練技巧

- **增加訓練步數**：`--timesteps 5000000` 效果通常更好
- **調整獎勵**：在 `two_stick_env.py` 的 `step()` 裡修改 `reward` 公式
- **調整關節阻尼**：`damping` 值越大關節越「黏」，越小越靈活
- **多關節生物**：相應增加 `action_space` 維度（幾個 motor 就幾維）

---

## 授權

MIT License
