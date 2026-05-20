"""
PPO 訓練腳本 - 兩棒一關節行走生物
===================================
特色:
  - GPU 加速 (若有 CUDA 自動啟用)
  - 多進程平行環境 (SubprocVecEnv)
  - VecNormalize 觀測/獎勵正規化
  - EvalCallback 自動存最佳模型
  - TensorBoard 訓練監控

使用方式:
  python train.py              # 開始訓練
  python train.py --timesteps 3000000   # 自訂訓練步數
  tensorboard --logdir tensorboard      # 監控訓練曲線
"""

import argparse
import os

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from two_stick_env import TwoStickWalker


def make_env():
    return TwoStickWalker()


def main(total_timesteps: int = 2_000_000):
    # ── 裝置選擇 ──────────────────────────────────────────
    # MLP 網路（137K 參數）在 CPU 上比 GPU 快：GPU 的 kernel 啟動 overhead
    # 遠大於小型矩陣運算的收益；物理模擬 (MuJoCo) 本身也在 CPU 上執行。
    device = "cpu"
    print(f"{'='*50}")
    print(f"  訓練裝置 : CPU  (MLP 最佳選擇)")
    if torch.cuda.is_available():
        print(f"  GPU 可用  : {torch.cuda.get_device_name(0)} (保留給 CNN/視覺任務)")
    print(f"{'='*50}\n")

    # ── 目錄 ──────────────────────────────────────────────
    for d in ("models/best", "models/checkpoints", "logs", "tensorboard"):
        os.makedirs(d, exist_ok=True)

    # ── 訓練環境（多進程平行） ────────────────────────────
    n_envs = 8   # 同時跑 8 個物理引擎

    train_env = make_vec_env(
        make_env,
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
    )

    # ── 評估環境 ──────────────────────────────────────────
    eval_env = make_vec_env(make_env, n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        training=False,
        clip_obs=10.0,
    )

    # ── 回呼函式 ──────────────────────────────────────────
    eval_freq = max(10_000 // n_envs, 1)

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path="models/best",
            log_path="logs",
            eval_freq=eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            render=False,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(100_000 // n_envs, 1),
            save_path="models/checkpoints",
            name_prefix="ppo_two_stick",
            verbose=1,
        ),
    ]

    # ── PPO 模型 ──────────────────────────────────────────
    model = PPO(
        "MlpPolicy",
        train_env,
        # ── 超參數 ────────────────────────────────────────
        learning_rate=3e-4,
        n_steps=2048,          # 每次收集的步數（每個 env）
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        clip_range_vf=None,
        ent_coef=0.005,        # 熵鼓勵，避免過早收斂
        vf_coef=0.5,
        max_grad_norm=0.5,
        # ── 網路結構 ──────────────────────────────────────
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        ),
        verbose=1,
        device=device,
        tensorboard_log="tensorboard",
    )

    print(f"模型參數量 : {sum(p.numel() for p in model.policy.parameters()):,}")
    print(f"平行環境數 : {n_envs}")
    print(f"目標訓練步 : {total_timesteps:,}")
    print(f"\n▶ 開始訓練... (可用 tensorboard --logdir tensorboard 監控)\n")

    # ── 訓練 ──────────────────────────────────────────────
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=True,
    )

    # ── 儲存 ──────────────────────────────────────────────
    model.save("models/final_model")
    train_env.save("models/vec_normalize.pkl")

    print("\n✔ 訓練完成！")
    print("  最佳模型 → models/best/best_model.zip")
    print("  最終模型 → models/final_model.zip")
    print("  統計資料 → models/vec_normalize.pkl")
    print("\n執行 python visualize.py 觀看成果")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="訓練兩棒一關節 PPO 行走生物")
    parser.add_argument(
        "--timesteps", type=int, default=2_000_000,
        help="總訓練步數 (預設 2,000,000)"
    )
    args = parser.parse_args()
    main(total_timesteps=args.timesteps)
