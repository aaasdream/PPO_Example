"""
視覺化腳本 - 觀看訓練完成的兩棒行走生物
=========================================
使用方式:
  python visualize.py              # 用最佳模型
  python visualize.py --random     # 用隨機動作測試環境
  python visualize.py --episodes 5 # 跑 5 回合後停止
"""

import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from two_stick_env import TwoStickWalker


def make_render_env():
    return TwoStickWalker(render_mode="human")


def run_episode(model, env, deterministic: bool = True) -> tuple[float, float]:
    """執行一回合，回傳 (累積獎勵, 最終 X 距離)"""
    obs = env.reset()
    total_reward = 0.0
    x_pos = 0.0

    while True:
        if model is not None:
            action, _ = model.predict(obs, deterministic=deterministic)
        else:
            action = env.action_space.sample()[None]  # 隨機動作

        obs, reward, done, info = env.step(action)
        total_reward += float(reward[0])
        x_pos = float(info[0].get("x_position", 0.0))
        time.sleep(1 / 30)   # ~30 fps，約半速播放

        if done[0]:
            break

    return total_reward, x_pos


def main(n_episodes: int = 20, use_random: bool = False):
    # ── 建立渲染環境 ──────────────────────────────────────
    env = DummyVecEnv([make_render_env])

    model = None
    if not use_random:
        # 搜尋可用模型
        candidates = [
            "models/best/best_model.zip",
            "models/final_model.zip",
        ]
        model_path = next((p for p in candidates if os.path.exists(p)), None)

        if model_path is None:
            print("❌ 找不到訓練好的模型！")
            print("   請先執行: python train.py")
            env.close()
            return

        print(f"✔ 載入模型: {model_path}")
        model = PPO.load(model_path, device="cpu")

        # 載入觀測正規化統計
        norm_path = "models/vec_normalize.pkl"
        if os.path.exists(norm_path):
            env = VecNormalize.load(norm_path, env)
            env.training = False
            env.norm_reward = False
            print(f"✔ 載入 VecNormalize: {norm_path}")
        else:
            print("⚠  未找到 vec_normalize.pkl，使用原始觀測值")
    else:
        print("▶ 使用隨機動作（測試環境物理）")

    print("\n按 Ctrl+C 隨時停止\n")
    print(f"{'回合':>5}  {'累積獎勵':>12}  {'走距 (m)':>10}")
    print("-" * 35)

    x_max = -np.inf

    try:
        for ep in range(1, n_episodes + 1):
            total_rew, x_dist = run_episode(model, env, deterministic=True)
            x_max = max(x_max, x_dist)
            print(f"{ep:>5}  {total_rew:>12.2f}  {x_dist:>10.3f}")
    except KeyboardInterrupt:
        print("\n已中止。")
    finally:
        print(f"\n最遠走距: {x_max:.3f} m")
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="視覺化兩棒行走生物")
    parser.add_argument("--episodes", type=int, default=20, help="執行回合數")
    parser.add_argument("--random",   action="store_true", help="使用隨機動作")
    args = parser.parse_args()
    main(n_episodes=args.episodes, use_random=args.random)
