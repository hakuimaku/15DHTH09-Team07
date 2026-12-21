"""
Bước 3: Đánh giá Zero-Shot trên 3 nhiệm vụ tự thiết kế ngoài tập đánh giá gốc (OOD Tasks)
- custom_backward_walk: Đi lùi vận tốc vx = -1.0 m/s
- custom_sidestep_left: Đi ngang sang trái vận tốc vy = +0.8 m/s
- custom_crouch_balance: Hạ trọng tâm đứng thăng bằng tại z = 0.65 m
Đề tài HR-05 - Nhóm 07 (15DHTH09) - HUIT
"""
import os
import h5py
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from metamotivo.fb_cpr.huggingface import FBcprModel
from humenv import make_humenv

MODEL_ID = "facebook/metamotivo-S-1"
SEEDS = [10, 20, 30, 40, 50]
MAX_STEPS = 500


def get_base_env(env):
    unwrapped = env.unwrapped
    if hasattr(unwrapped, "envs"):
        return unwrapped.envs[0].unwrapped
    return unwrapped


def get_mj_model_and_data(env):
    base = get_base_env(env)
    if hasattr(base, "physics"):
        return base.physics.model.ptr, base.physics.data.ptr
    if hasattr(base, "model") and hasattr(base, "data"):
        return base.model, base.data
    raise AttributeError("Không tìm thấy mjModel/mjData trong HumEnv wrapper.")


def extract_obs(obs):
    if isinstance(obs, dict):
        for k in ("observation", "proprio", "obs", "state"):
            if k in obs:
                obs = obs[k]
                break
        else:
            obs = next(iter(obs.values()))
    if hasattr(obs, "detach"):
        obs = obs.detach().cpu().numpy()
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[None, :]
    return obs


def select_action(model, obs, z):
    import torch

    obs_np = extract_obs(obs)
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = torch.device(getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu"))

    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=dev)
    if obs_t.ndim == 1:
        obs_t = obs_t.unsqueeze(0)

    if hasattr(z, "detach"):
        z_t = z.detach().to(device=dev, dtype=torch.float32)
    else:
        z_t = torch.as_tensor(z, dtype=torch.float32, device=dev)
    if z_t.ndim == 1:
        z_t = z_t.unsqueeze(0)
    if z_t.shape[0] != obs_t.shape[0]:
        z_t = z_t.expand(obs_t.shape[0], -1)

    with torch.no_grad():
        action = model.act(obs_t, z_t, mean=True)

    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    action = np.asarray(action, dtype=np.float32)
    if action.ndim == 1:
        action = action[None, :]
    return action


def infer_z_from_custom_reward(model, buffer_path: str, reward_fn, batch_size: int = 50000):
    """Tính reward từ trạng thái vật lý (qpos/qvel) trên buffer và suy luận vector tiềm ẩn z."""
    import torch

    with h5py.File(buffer_path, "r") as f:
        obs_key = "next_observation" if "next_observation" in f else "observation"
        total_samples = f[obs_key].shape[0]
        idx = np.random.default_rng(42).choice(
            total_samples, size=min(batch_size, total_samples), replace=False
        )
        idx.sort()
        obs_sample = np.asarray(f[obs_key][idx], dtype=np.float32)

        if "qpos" in f and "qvel" in f:
            qpos_s = np.asarray(f["qpos"][idx], dtype=np.float32)
            qvel_s = np.asarray(f["qvel"][idx], dtype=np.float32)
            z_h = qpos_s[:, 2]
            vx = qvel_s[:, 0]
            vy = qvel_s[:, 1]
        elif "physics" in f:
            phys_s = np.asarray(f["physics"][idx], dtype=np.float32)
            z_h = phys_s[:, 2]
            vx = phys_s[:, 76]
            vy = phys_s[:, 77]
        else:
            # Trong obs SMPL HumEnv: idx 0 = z, idx 74 = vx, idx 75 = vy
            z_h = obs_sample[:, 0]
            vx = obs_sample[:, 74]
            vy = obs_sample[:, 75]

    rewards = reward_fn(z_h, vx, vy).astype(np.float32)
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = torch.device(getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu"))

    obs_t = torch.as_tensor(obs_sample, dtype=torch.float32, device=dev)
    rew_1d = torch.as_tensor(rewards.reshape(-1), dtype=torch.float32, device=dev)
    rew_2d = rew_1d.unsqueeze(-1)
    for obs_in, rew_in in [(obs_t, rew_2d), (obs_t, rew_1d), (obs_sample, rewards.reshape(-1, 1)), (obs_sample, rewards)]:
        try:
            return model.reward_inference(next_obs=obs_in, reward=rew_in)
        except Exception:
            continue
    return model.reward_inference(obs_t, rew_2d)


def reward_backward_walk(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    upright = np.exp(-5.0 * np.maximum(0.0, 0.85 - z_height) ** 2)
    vel_track = np.exp(-2.0 * (vx - (-1.0)) ** 2 - 1.0 * (vy ** 2))
    return upright * vel_track


def reward_sidestep_left(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    upright = np.exp(-5.0 * np.maximum(0.0, 0.85 - z_height) ** 2)
    vel_track = np.exp(-2.0 * (vy - 0.8) ** 2 - 1.5 * (vx ** 2))
    return upright * vel_track


def reward_crouch_balance(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    height_track = np.exp(-15.0 * (z_height - 0.65) ** 2)
    stillness = np.exp(-3.0 * (vx ** 2 + vy ** 2))
    return height_track * stillness


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    if "model" not in globals():
        model = FBcprModel.from_pretrained(MODEL_ID)
    if "buffer_path" not in globals():
        buffer_path = hf_hub_download(
            repo_id=MODEL_ID,
            filename="data/buffer_inference_500000.hdf5",
            repo_type="model",
            local_dir="metamotivo-S-1-datasets",
        )

    custom_tasks = {
        "custom_backward_walk": reward_backward_walk,
        "custom_sidestep_left": reward_sidestep_left,
        "custom_crouch_balance": reward_crouch_balance,
    }

    records_step3 = []
    for name, fn in custom_tasks.items():
        z = infer_z_from_custom_reward(model, buffer_path, fn)
        env, _ = make_humenv(num_envs=1, task="move-ego-0-0")
        _, mj_data = get_mj_model_and_data(env)

        ep_returns, ep_vx, ep_vy, ep_z = [], [], [], []
        for seed in SEEDS:
            obs, _ = env.reset(seed=seed)
            obs = extract_obs(obs)
            total_r, vx_list, vy_list, z_list = 0.0, [], [], []
            for _ in range(MAX_STEPS):
                action = select_action(model, obs, z)
                obs, _, terminated, truncated, _ = env.step(action)
                obs = extract_obs(obs)
                z_val = float(mj_data.qpos[2])
                vx_val = float(mj_data.qvel[0])
                vy_val = float(mj_data.qvel[1])
                r_custom = float(fn(np.array([z_val]), np.array([vx_val]), np.array([vy_val]))[0])
                total_r += r_custom
                z_list.append(z_val)
                vx_list.append(vx_val)
                vy_list.append(vy_val)
                if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
                    break
            ep_returns.append(total_r)
            ep_vx.append(np.mean(vx_list))
            ep_vy.append(np.mean(vy_list))
            ep_z.append(np.mean(z_list))

        env.close()
        row = {
            "custom_task": name,
            "mean_return": float(np.mean(ep_returns)),
            "std_return": float(np.std(ep_returns, ddof=1)),
            "avg_vx": float(np.mean(ep_vx)),
            "avg_vy": float(np.mean(ep_vy)),
            "avg_z_height": float(np.mean(ep_z)),
        }
        records_step3.append(row)
        print(
            f"[Custom OOD] {name:22s} | Return: {row['mean_return']:7.2f} ± {row['std_return']:5.2f} | "
            f"vx={row['avg_vx']:+.2f}, vy={row['avg_vy']:+.2f}, z={row['avg_z_height']:.2f}m"
        )

    out_csv_3 = "results/step3_custom_tasks.csv"
    pd.DataFrame(records_step3).to_csv(out_csv_3, index=False)
    print(f"[DONE] Đã lưu kết quả nhiệm vụ mở rộng tại {out_csv_3}")
