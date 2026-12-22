import warnings
import numpy as np
import torch
from pathlib import Path
from imitation.datasets.bc_dataset import BCDatasetContinuous
class SACReplayBuffer:
    """
    Dual-Source Replay Buffer for SAC.
    Maintains a permanent offline expert dataset partition and a 
    circular online exploration partition to prevent data dilution.
    """
    def __init__(self, capacity, device="cpu", expert_ratio=0.5):
        self.capacity = int(capacity)
        self.device = device
        self.expert_ratio = expert_ratio

        # Online Buffer Trackers (Circular FIFO)
        self.ptr = 0
        self.online_size = 0
        self.total_size = 0

        # Lazily initialized arrays for Online Exploration Data
        self.grid_obs = None
        self.scalar_obs = None
        self.actions = None
        self.rewards = None
        self.next_grid_obs = None
        self.next_scalar_obs = None
        self.dones = None

        # Permanent Expert Dataset Arrays
        self.has_expert = False
        self.expert_size = 0
        self.exp_grid_obs = None
        self.exp_scalar_obs = None
        self.exp_actions = None
        self.exp_rewards = None
        self.exp_next_grid_obs = None
        self.exp_scalar_obs_next = None
        self.exp_dones = None

    def _lazy_init(self, grid_shape, scalar_dim, action_dim):
        self.grid_obs = np.zeros((self.capacity, *grid_shape), dtype=np.float32)
        self.scalar_obs = np.zeros((self.capacity, scalar_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_grid_obs = np.zeros((self.capacity, *grid_shape), dtype=np.float32)
        self.next_scalar_obs = np.zeros((self.capacity, scalar_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)

    def _format_grid_batch(self, presence_arr, speed_x_arr, speed_y_arr, expert_dataset):
        """Format (N, W, H, Wd) raw grid arrays into (N, W*C, H, Wd) float32 matching BCDataset."""
        N, W, H, Wd = presence_arr.shape
        channels = 5 if expert_dataset.one_hot_presence else 3
        out = np.empty((N, W * channels, H, Wd), dtype=np.float32)

        chunk_size = 4096
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            pres = presence_arr[start:end]
            vx = expert_dataset._normalize(speed_x_arr[start:end], "obs_speed_x").astype(np.float32, copy=False)
            vy = expert_dataset._normalize(speed_y_arr[start:end], "obs_speed_y").astype(np.float32, copy=False)

            if expert_dataset.one_hot_presence:
                mask_v = (pres == 1).astype(np.float32)
                mask_w = (pres == 2).astype(np.float32)
                mask_e = ((pres == 3) | (pres == 9)).astype(np.float32)
                stacked = np.stack([mask_v, mask_w, mask_e, vx, vy], axis=2)  # (B, W, 5, H, Wd)
            else:
                pres_f = pres.astype(np.float32)
                stacked = np.stack([pres_f, vx, vy], axis=2)  # (B, W, 3, H, Wd)

            out[start:end] = stacked.reshape(end - start, W * channels, H, Wd)

        return out

    def load_offline_dataset(self, npz_path, dataset_cfg=None):
        """Loads and locks compiled expert data using the BCDataset loader."""
        print(f"[BUFFER] Loading permanent expert data from: {npz_path}")

        # Instantiate the dataset to handle all one-hot encoding, normalization, and bounds
        expert_dataset = BCDatasetContinuous(str(npz_path), one_hot_presence=True, cfg=dataset_cfg)
        keep_mask = getattr(expert_dataset, "keep_mask", None)

        self.expert_size = len(expert_dataset)
        if self.expert_size == 0:
            self.has_expert = False
            self.total_size = self.online_size
            print("[BUFFER] Expert dataset has 0 transitions after filtering.")
            return

        # Load the raw data to extract rewards, dones, and saved next-state transitions
        with np.load(npz_path, allow_pickle=True) as data:
            dones = (
                data["dones"].astype(np.float32).reshape(-1, 1)
                if "dones" in data
                else data["terminated"].astype(np.float32).reshape(-1, 1)
            )
            rewards = data["rewards"].astype(np.float32).reshape(-1, 1)

            if keep_mask is not None:
                dones = dones[keep_mask]
                rewards = rewards[keep_mask]

            if len(rewards) != self.expert_size or len(dones) != self.expert_size:
                raise ValueError(
                    f"Expert dataset alignment mismatch: obs={self.expert_size}, "
                    f"rewards={len(rewards)}, dones={len(dones)}"
                )

            scalar_keys = list(getattr(expert_dataset, "scalar_keys_in_order", []))
            has_saved_next = (
                "next_obs_presence" in data.files
                and "next_obs_speed_x" in data.files
                and "next_obs_speed_y" in data.files
                and all(f"next_{k}" in data.files for k in scalar_keys)
            )

            print("[BUFFER] Extracting and formatting expert tensors...")

            self.exp_grid_obs = self._format_grid_batch(
                expert_dataset.presence,
                expert_dataset.speed_x,
                expert_dataset.speed_y,
                expert_dataset,
            )
            self.exp_scalar_obs = expert_dataset.scalars.astype(np.float32, copy=True)
            self.exp_actions = expert_dataset.targets.astype(np.float32, copy=True)
            self.exp_rewards = rewards.astype(np.float32, copy=True)
            self.exp_dones = dones.astype(np.float32, copy=True)

            if has_saved_next:
                next_pres = data["next_obs_presence"].astype(np.int64)
                next_sx = data["next_obs_speed_x"].astype(np.float32)
                next_sy = data["next_obs_speed_y"].astype(np.float32)
                if keep_mask is not None:
                    next_pres = next_pres[keep_mask]
                    next_sx = next_sx[keep_mask]
                    next_sy = next_sy[keep_mask]

                self.exp_next_grid_obs = self._format_grid_batch(
                    next_pres, next_sx, next_sy, expert_dataset
                )

                if scalar_keys:
                    next_scalar_cols = []
                    for key in scalar_keys:
                        arr = data[f"next_{key}"].astype(np.float32)
                        if keep_mask is not None:
                            arr = arr[keep_mask]
                        if arr.ndim == 1:
                            arr = arr[:, None]
                        arr = expert_dataset._normalize(arr, key).astype(np.float32, copy=False)
                        next_scalar_cols.append(arr)
                    self.exp_scalar_obs_next = np.concatenate(next_scalar_cols, axis=1).astype(np.float32, copy=False)
                else:
                    self.exp_scalar_obs_next = np.zeros_like(self.exp_scalar_obs)
            else:
                # Legacy fallback when an older dataset lacks saved next_obs_* arrays
                msg = (
                    f"[BUFFER WARN] LEGACY FALLBACK ENTERED: '{npz_path}' is missing saved "
                    f"next_obs_* arrays; pairing row i with row i+1 (episode boundaries will "
                    f"splice across episodes!). Rebuild via scripts/rebuild_buffer.bat."
                )
                print(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
                next_idxs = np.minimum(np.arange(self.expert_size) + 1, self.expert_size - 1)
                self.exp_next_grid_obs = self.exp_grid_obs[next_idxs].copy()
                self.exp_scalar_obs_next = self.exp_scalar_obs[next_idxs].copy()

        self.has_expert = True
        self.total_size = self.online_size + self.expert_size
        print(f"[BUFFER] Locked {self.expert_size} permanent expert transitions in buffer.")
        
        
        
        
        
    def add(self, grid_obs, scalar_obs, action, reward, next_grid_obs, next_scalar_obs, done):
        """Appends a single transition into the circular online partition."""
        grid_obs = np.asarray(grid_obs, dtype=np.float32)
        scalar_obs = np.asarray(scalar_obs, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)
        next_grid_obs = np.asarray(next_grid_obs, dtype=np.float32)
        next_scalar_obs = np.asarray(next_scalar_obs, dtype=np.float32)

        if self.grid_obs is None:
            self._lazy_init(grid_obs.shape, scalar_obs.shape[0], action.shape[0])

        idx = self.ptr
        self.grid_obs[idx] = grid_obs
        self.scalar_obs[idx] = scalar_obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_grid_obs[idx] = next_grid_obs
        self.next_scalar_obs[idx] = next_scalar_obs
        self.dones[idx] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.online_size = min(self.online_size + 1, self.capacity)
        self.total_size = self.online_size + self.expert_size

    def sample(self, batch_size):
        assert self.total_size > 0, "Replay buffer is empty!"
        batch_size = int(batch_size)

        if self.has_expert and self.online_size > 0:
            # Determine split bounds
            n_expert = int(batch_size * self.expert_ratio)
            n_online = batch_size - n_expert

            exp_idxs = np.random.randint(0, self.expert_size, size=n_expert)
            on_idxs = np.random.randint(0, self.online_size, size=n_online)

            # Reconstruct batch arrays natively via stacked lookups
            g = np.concatenate([self.exp_grid_obs[exp_idxs], self.grid_obs[on_idxs]], axis=0)
            s = np.concatenate([self.exp_scalar_obs[exp_idxs], self.scalar_obs[on_idxs]], axis=0)
            a = np.concatenate([self.exp_actions[exp_idxs], self.actions[on_idxs]], axis=0)
            r = np.concatenate([self.exp_rewards[exp_idxs], self.rewards[on_idxs]], axis=0)
            g_next = np.concatenate([self.exp_next_grid_obs[exp_idxs], self.next_grid_obs[on_idxs]], axis=0)
            s_next = np.concatenate([self.exp_scalar_obs_next[exp_idxs], self.next_scalar_obs[on_idxs]], axis=0)
            d = np.concatenate([self.exp_dones[exp_idxs], self.dones[on_idxs]], axis=0)

        elif self.has_expert:
            # Replay buffer has only expert data (e.g., during startup warmup steps)
            idxs = np.random.randint(0, self.expert_size, size=batch_size)
            g, s, a, r = self.exp_grid_obs[idxs], self.exp_scalar_obs[idxs], self.exp_actions[idxs], self.exp_rewards[idxs]
            g_next, s_next, d = self.exp_next_grid_obs[idxs], self.exp_scalar_obs_next[idxs], self.exp_dones[idxs]
        else:
            # Replay buffer has only online exploration data
            idxs = np.random.randint(0, self.online_size, size=batch_size)
            g, s, a, r = self.grid_obs[idxs], self.scalar_obs[idxs], self.actions[idxs], self.rewards[idxs]
            g_next, s_next, d = self.next_grid_obs[idxs], self.next_scalar_obs[idxs], self.dones[idxs]

        # Push uniform float matrices out as device-resident tensors
        return (
            torch.tensor(g, dtype=torch.float32, device=self.device),
            torch.tensor(s, dtype=torch.float32, device=self.device),
            torch.tensor(a, dtype=torch.float32, device=self.device),
            torch.tensor(r, dtype=torch.float32, device=self.device),
            torch.tensor(g_next, dtype=torch.float32, device=self.device),
            torch.tensor(s_next, dtype=torch.float32, device=self.device),
            torch.tensor(d, dtype=torch.float32, device=self.device)
        )

    def __len__(self):
        return self.total_size