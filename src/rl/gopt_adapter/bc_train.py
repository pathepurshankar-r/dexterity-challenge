"""Phase 6g — BC warm-start training + evaluation.

Trains a small CNN+MLP policy head on the BC dataset collected by
``scripts/collect_bc_trajectories.py``. The model is deliberately
lightweight (NOT the full GOPT transformer) — its job is only to prove
that DBLF's placements are learnable from the observation dict. Phase 7
warmstarts the real transformer on the same dataset.

Gate: BC-warmstarted policy reaches mean density ≥ 0.40 on 100 sim
episodes (eval in argmax-over-masked-logits mode).

Writes:
* ``checkpoints/bc_warmstart.pt`` — the trained weights
* ``results/phase6g_bc_eval.json`` — eval summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.rl.gopt_adapter.box_sampler import EmpiricalBoxSampler
from src.rl.gopt_adapter.env import DexterityPackingEnv, EnvConfig


class BCPolicy(nn.Module):
    """Minimal CNN (heightmap) + MLP (items + EMS + scalars) → action logits."""

    def __init__(
        self,
        k_placement: int = 80,
        n_ori: int = 6,
        hm_hw: tuple[int, int] = (100, 130),
        embed_size: int = 128,
    ):
        super().__init__()
        self.k_placement = k_placement
        self.n_ori = n_ori
        self.action_n = k_placement * n_ori

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, embed_size),
            nn.ReLU(),
        )
        box_dim = n_ori * 3
        ems_dim = k_placement * 6
        scalar_dim = 3
        self.mlp = nn.Sequential(
            nn.Linear(box_dim + ems_dim + scalar_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embed_size),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(embed_size * 2, embed_size),
            nn.ReLU(),
            nn.Linear(embed_size, self.action_n),
        )

    def forward(
        self,
        heightmap: torch.Tensor,
        box_dims: torch.Tensor,
        ems_list: torch.Tensor,
        scalars: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = heightmap.shape[0]
        v_cnn = self.cnn(heightmap)  # (B, embed)
        v_mlp = self.mlp(torch.cat([
            box_dims.reshape(B, -1),
            ems_list.reshape(B, -1),
            scalars.reshape(B, -1),
        ], dim=-1))
        logits = self.head(torch.cat([v_cnn, v_mlp], dim=-1))  # (B, action_n)
        if action_mask is not None:
            flat_mask = action_mask.reshape(B, -1).bool()
            logits = logits.masked_fill(~flat_mask, float("-inf"))
        return logits


def _load_dataset(path: Path) -> dict:
    npz = np.load(path)
    return {
        "heightmap": torch.from_numpy(npz["heightmap"]).float(),
        "current_box_dims": torch.from_numpy(npz["current_box_dims"]).float(),
        "ems_list": torch.from_numpy(npz["ems_list"]).float(),
        "action_mask": torch.from_numpy(npz["action_mask"]).to(torch.int8),
        "scalars": torch.from_numpy(npz["scalars"]).float(),
        "actions": torch.from_numpy(npz["actions"]).long(),
    }


def train(
    dataset: dict,
    *,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cpu",
) -> BCPolicy:
    ds = TensorDataset(
        dataset["heightmap"],
        dataset["current_box_dims"],
        dataset["ems_list"],
        dataset["scalars"],
        dataset["action_mask"],
        dataset["actions"],
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    policy = BCPolicy(
        k_placement=dataset["ems_list"].shape[1],
        n_ori=dataset["current_box_dims"].shape[1],
    ).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    for epoch in range(epochs):
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for hm, box, ems, sc, mask, action in loader:
            hm = hm.to(device); box = box.to(device); ems = ems.to(device)
            sc = sc.to(device); mask = mask.to(device); action = action.to(device)
            logits = policy(hm, box, ems, sc, action_mask=mask)
            loss = F.cross_entropy(logits, action)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss) * hm.shape[0]
            tot_correct += int((logits.argmax(dim=-1) == action).sum())
            tot_n += hm.shape[0]
        print(f"  epoch {epoch+1}/{epochs}: loss={tot_loss/tot_n:.4f}  acc={tot_correct/tot_n:.3f}")

    return policy


def evaluate(
    policy: BCPolicy,
    episodes: int = 100,
    seed_base: int = 1000,
    device: str = "cpu",
    sequence_length: int = 300,
) -> dict:
    try:
        sampler = EmpiricalBoxSampler.from_jsonl()
    except FileNotFoundError:
        sampler = EmpiricalBoxSampler.fallback_uniform(n=2000, seed=0)
    env = DexterityPackingEnv(
        sampler, EnvConfig(sequence_length=sequence_length), use_6_orientations=True,
    )
    policy.eval()
    densities: list[float] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        for _ in range(200):
            hm = torch.from_numpy(obs["heightmap"]).float().unsqueeze(0).to(device)
            box = torch.from_numpy(obs["current_box_dims"]).float().unsqueeze(0).to(device)
            ems = torch.from_numpy(obs["ems_list"]).float().unsqueeze(0).to(device)
            sc = torch.from_numpy(np.concatenate([
                obs["current_density"], obs["max_x_normalized"], obs["boxes_remaining_normalized"]
            ])).float().unsqueeze(0).to(device)
            mask = torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = policy(hm, box, ems, sc, action_mask=mask)
            action = int(logits.argmax(dim=-1).item())
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        densities.append(float(obs["current_density"][0]))
    return {
        "episodes": episodes,
        "mean_density": float(np.mean(densities)),
        "median_density": float(np.median(densities)),
        "std_density": float(np.std(densities)),
        "min_density": float(np.min(densities)),
        "max_density": float(np.max(densities)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/bc_dataset.npz"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/bc_warmstart.pt"))
    ap.add_argument("--eval-out", type=Path, default=Path("results/phase6g_bc_eval.json"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()

    print(f"[bc-train] loading dataset from {args.dataset}")
    ds = _load_dataset(args.dataset)
    print(f"[bc-train] {ds['actions'].shape[0]} pairs")

    policy = train(ds, epochs=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"[bc-train] saved {args.out}")

    print(f"[bc-train] evaluating on {args.episodes} sim episodes (seq_len=300)...")
    eval_result = evaluate(policy, episodes=args.episodes, sequence_length=300)
    print(f"  mean={eval_result['mean_density']:.4f}  "
          f"median={eval_result['median_density']:.4f}  "
          f"std={eval_result['std_density']:.4f}")

    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    gate_pass = eval_result["mean_density"] >= 0.40
    args.eval_out.write_text(json.dumps({
        "phase": "6g",
        "dataset_size": int(ds["actions"].shape[0]),
        "epochs": args.epochs,
        "eval": eval_result,
        "gate_min": 0.40,
        "gate_passes": gate_pass,
    }, indent=2))
    print(f"[bc-train] gate (≥0.40 mean density): {'✅ PASS' if gate_pass else '❌ FAIL'}")
    print(f"[bc-train] wrote {args.eval_out}")


if __name__ == "__main__":
    main()
