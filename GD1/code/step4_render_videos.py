"""
Bước 4: Xuất video minh họa thực nghiệm MuJoCo (.mp4) trên môi trường headless (EGL / OSMesa)
Đề tài HR-05 - Nhóm 07 (15DHTH09) - HUIT
"""
import os
import h5py
import imageio
import numpy as np
import mujoco
from huggingface_hub import hf_hub_download
from metamotivo.fb_cpr.huggingface import FBcprModel
from humenv import make_humenv

MODEL_ID = "facebook/metamotivo-S-1"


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
    """Chuyển obs và z sang đúng torch.Tensor 2D cùng device trước khi gọi model.act."""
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


def _call_reward_inference(model, next_obs_np: np.ndarray, rewards_np: np.ndarray):
    import torch

    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = torch.device(getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu"))

    obs_t = torch.as_tensor(next_obs_np, dtype=torch.float32, device=dev)
    rew_1d = torch.as_tensor(rewards_np.reshape(-1), dtype=torch.float32, device=dev)
    rew_2d = rew_1d.unsqueeze(-1)

    for obs_in, rew_in in [
        (obs_t, rew_2d),
        (obs_t, rew_1d),
        (next_obs_np, rewards_np.reshape(-1, 1)),
        (next_obs_np, rewards_np.reshape(-1)),
    ]:
        try:
            return model.reward_inference(next_obs=obs_in, reward=rew_in)
        except Exception:
            continue
    return model.reward_inference(obs_t, rew_2d)


def _eval_humenv_task_batch(base_env, mj_model, mj_data, qpos_s, qvel_s, act_s):
    import mujoco

    task_fn = getattr(base_env, "task", None)
    if task_fn is None:
        return None

    # Xác định chữ ký hàm task_fn bằng mẫu đầu tiên
    mj_data.qpos[:] = qpos_s[0]
    mj_data.qvel[:] = qvel_s[0]
    mujoco.mj_forward(mj_model, mj_data)

    mode = None
    for candidate in ("model_data_act", "model_data", "physics"):
        try:
            if candidate == "model_data_act":
                _ = float(task_fn(mj_model, mj_data, act_s[0]))
            elif candidate == "model_data":
                _ = float(task_fn(mj_model, mj_data))
            elif candidate == "physics" and hasattr(base_env, "physics"):
                _ = float(task_fn(base_env.physics))
            else:
                continue
            mode = candidate
            break
        except Exception:
            continue

    if mode is None:
        return None

    rewards = np.zeros(len(qpos_s), dtype=np.float32)
    for i in range(len(qpos_s)):
        mj_data.qpos[:] = qpos_s[i]
        mj_data.qvel[:] = qvel_s[i]
        mujoco.mj_forward(mj_model, mj_data)
        if mode == "model_data_act":
            rewards[i] = float(task_fn(mj_model, mj_data, act_s[i]))
        elif mode == "model_data":
            rewards[i] = float(task_fn(mj_model, mj_data))
        else:
            rewards[i] = float(task_fn(base_env.physics))
    return rewards


def _analytic_task_reward(task_name: str, z_h: np.ndarray, vx: np.ndarray, vy: np.ndarray, wz: np.ndarray):
    upright = np.exp(-5.0 * np.maximum(0.0, 0.85 - z_h) ** 2)
    if task_name.startswith("move-ego-"):
        parts = task_name.split("-")
        angle_rad = np.deg2rad(float(parts[2]))
        speed = float(parts[3])
        tx = speed * np.cos(angle_rad)
        ty = speed * np.sin(angle_rad)
        return (upright * np.exp(-2.0 * ((vx - tx) ** 2 + (vy - ty) ** 2))).astype(np.float32)
    if task_name.startswith("rotate-z-"):
        target_wz = float(task_name.split("-")[-1])
        return (upright * np.exp(-2.0 * (wz - target_wz) ** 2)).astype(np.float32)
    if task_name.startswith("jump-"):
        target_z = float(task_name.split("-")[-1])
        return np.exp(-8.0 * (z_h - target_z) ** 2).astype(np.float32)
    return (upright * np.exp(-1.0 * (vx ** 2 + vy ** 2))).astype(np.float32)


def infer_z_from_env_task(model, env, buffer_path: str, task_name: str = "move-ego-0-0", batch_size: int = 25000):
    """Tính reward của nhiệm vụ HumEnv trên buffer_inference_500000.hdf5 rồi suy luận vector z."""
    import h5py

    base_env = get_base_env(env)
    mj_model, mj_data = get_mj_model_and_data(env)

    with h5py.File(buffer_path, "r") as f:
        obs_key = "next_observation" if "next_observation" in f else "observation"
        total_samples = f[obs_key].shape[0]
        idx = np.random.default_rng(42).choice(
            total_samples, size=min(batch_size, total_samples), replace=False
        )
        idx.sort()
        next_obs_sample = np.asarray(f[obs_key][idx], dtype=np.float32)

        rewards = None
        if "qpos" in f and "qvel" in f:
            qpos_s = np.asarray(f["qpos"][idx], dtype=np.float64)
            qvel_s = np.asarray(f["qvel"][idx], dtype=np.float64)
            act_s = (
                np.asarray(f["action"][idx], dtype=np.float32)
                if "action" in f
                else np.zeros((len(idx), mj_model.nu), dtype=np.float32)
            )
            rewards = _eval_humenv_task_batch(base_env, mj_model, mj_data, qpos_s, qvel_s, act_s)
            if rewards is None:
                rewards = _analytic_task_reward(task_name, qpos_s[:, 2], qvel_s[:, 0], qvel_s[:, 1], qvel_s[:, 5])
        elif "physics" in f:
            phys_s = np.asarray(f["physics"][idx], dtype=np.float64)
            nq = mj_model.nq
            qpos_s = phys_s[:, :nq]
            qvel_s = phys_s[:, nq : nq + mj_model.nv]
            act_s = (
                np.asarray(f["action"][idx], dtype=np.float32)
                if "action" in f
                else np.zeros((len(idx), mj_model.nu), dtype=np.float32)
            )
            rewards = _eval_humenv_task_batch(base_env, mj_model, mj_data, qpos_s, qvel_s, act_s)
            if rewards is None:
                rewards = _analytic_task_reward(task_name, qpos_s[:, 2], qvel_s[:, 0], qvel_s[:, 1], qvel_s[:, 5])
        else:
            # Trong vector quan sát SMPL HumEnv: qpos[2:] (74 chiều) đứng đầu -> idx 0 là z; qvel bắt đầu từ idx 74 -> vx=74, vy=75, wz=79
            z_h = next_obs_sample[:, 0]
            vx = next_obs_sample[:, 74] if next_obs_sample.shape[1] > 79 else np.zeros_like(z_h)
            vy = next_obs_sample[:, 75] if next_obs_sample.shape[1] > 79 else np.zeros_like(z_h)
            wz = next_obs_sample[:, 79] if next_obs_sample.shape[1] > 79 else np.zeros_like(z_h)
            rewards = _analytic_task_reward(task_name, z_h, vx, vy, wz)

    return _call_reward_inference(model, next_obs_sample, rewards)



def infer_z_from_custom_reward(model, buffer_path: str, reward_fn, batch_size: int = 50000):
    with h5py.File(buffer_path, "r") as f:
        obs_key = "next_observation" if "next_observation" in f else "observation"
        total_samples = f[obs_key].shape[0]
        idx = np.random.default_rng(42).choice(
            total_samples, size=min(batch_size, total_samples), replace=False
        )
        idx.sort()
        obs_sample = np.asarray(f[obs_key][idx], dtype=np.float32)
        if "qpos" in f and "qvel" in f:
            z_h = np.asarray(f["qpos"][idx, 2], dtype=np.float32)
            vx = np.asarray(f["qvel"][idx, 0], dtype=np.float32)
            vy = np.asarray(f["qvel"][idx, 1], dtype=np.float32)
        elif "physics" in f:
            phys_s = np.asarray(f["physics"][idx], dtype=np.float32)
            z_h, vx, vy = phys_s[:, 2], phys_s[:, 76], phys_s[:, 77]
        else:
            z_h, vx, vy = obs_sample[:, 0], obs_sample[:, 74], obs_sample[:, 75]
    rewards = reward_fn(z_h, vx, vy).astype(np.float32)
    return _call_reward_inference(model, obs_sample, rewards)


def reward_backward_walk(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    upright = np.exp(-5.0 * np.maximum(0.0, 0.85 - z_height) ** 2)
    vel_track = np.exp(-2.0 * (vx - (-1.0)) ** 2 - 1.0 * (vy ** 2))
    return upright * vel_track


def reward_sidestep_left(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    upright = np.exp(-5.0 * np.maximum(0.0, 0.85 - z_height) ** 2)
    return upright * np.exp(-2.0 * (vy - 0.8) ** 2 - 1.5 * (vx ** 2))


def reward_crouch_balance(z_height: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    return np.exp(-15.0 * (z_height - 0.65) ** 2) * np.exp(-3.0 * (vx ** 2 + vy ** 2))


def capture_frame(env, renderer=None):
    frame = None
    try:
        frame = env.render()
        if isinstance(frame, (list, tuple)) and len(frame) > 0:
            frame = frame[0]
    except Exception:
        frame = None

    if frame is None:
        base = get_base_env(env)
        if hasattr(base, "physics"):
            try:
                frame = base.physics.render(height=480, width=640, camera_id=0)
            except Exception:
                frame = None

    if frame is None and renderer is not None:
        _, mj_data = get_mj_model_and_data(env)
        renderer.update_scene(mj_data, camera=0)
        frame = renderer.render()

    return frame


def record_rollout(model, task_name: str, z, out_path: str, mass_scale: float = 1.0, steps: int = 300):
    try:
        env, _ = make_humenv(num_envs=1, task=task_name, render_mode="rgb_array")
    except TypeError:
        env, _ = make_humenv(num_envs=1, task=task_name)

    mj_model, _ = get_mj_model_and_data(env)
    if mass_scale != 1.0:
        mj_model.body_mass[:] *= mass_scale

    renderer = None
    try:
        renderer = mujoco.Renderer(mj_model, height=480, width=640)
    except Exception:
        renderer = None

    obs, _ = env.reset(seed=42)
    obs = extract_obs(obs)
    frames = []
    for _ in range(steps):
        action = select_action(model, obs, z)
        obs, _, terminated, truncated, _ = env.step(action)
        obs = extract_obs(obs)
        frame = capture_frame(env, renderer)
        if frame is not None:
            frames.append(np.asarray(frame, dtype=np.uint8))
        if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
            break

    if renderer is not None:
        renderer.close()
    env.close()

    if frames:
        imageio.mimsave(out_path, frames, fps=30)
        print(f"[VIDEO OK] Đã xuất ({len(frames)} khung hình): {out_path}")
    else:
        print(f"[Cảnh báo] Không thu được khung hình cho {out_path}")


if __name__ == "__main__":
    os.makedirs("videos", exist_ok=True)
    model = FBcprModel.from_pretrained(MODEL_ID)
    buffer_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="data/buffer_inference_500000.hdf5",
        repo_type="model",
        local_dir="metamotivo-S-1-datasets",
    )

    env_tmp, _ = make_humenv(num_envs=1, task="move-ego-0-2")
    z_walk = infer_z_from_env_task(model, env_tmp, buffer_path, task_name="move-ego-0-2")
    env_tmp.close()
    record_rollout(model, "move-ego-0-2", z_walk, "videos/1_zero_shot_walk.mp4", mass_scale=1.0)
    record_rollout(model, "move-ego-0-2", z_walk, "videos/2_sim2sim_mass_1.5x.mp4", mass_scale=1.5)

    z_back = infer_z_from_custom_reward(model, buffer_path, reward_backward_walk)
    record_rollout(model, "move-ego-0-0", z_back, "videos/3_custom_backward_walk.mp4", mass_scale=1.0)

    z_side = infer_z_from_custom_reward(model, buffer_path, reward_sidestep_left)
    record_rollout(model, "move-ego-0-0", z_side, "videos/4_custom_sidestep_left.mp4", mass_scale=1.0)

    z_crouch = infer_z_from_custom_reward(model, buffer_path, reward_crouch_balance)
    record_rollout(model, "move-ego-0-0", z_crouch, "videos/5_custom_crouch_balance.mp4", mass_scale=1.0)
