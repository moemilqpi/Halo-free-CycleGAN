"""
Train the real-RBC unpaired wDPM model using a measured source map.

This script keeps the training/data/loss/monitoring logic of
train_redcell_real_unpaired_wdpm.py, but replaces the Gaussian source specified
by Nac=0.067 with a measured source loaded from:
    D:/cyclegan/gth_source_f.h5

The wDPM forward calls are therefore:
    Propagator(pred_clean, known_source, source_type="source")
    Propagator(clean_phase, known_source, source_type="source")

No paired quantitative test metrics are reported because the real halo and clean
phase domains are from different optical systems and are not registered pairs.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from function.functions import center_crop, set_seed
from function.loss_function import Adversarial_loss_D, Adversarial_loss_G, Loss_feature
from model.data_reading import QPM_Dataset
from model.initial_parameter import parse_args
from model.network_architecture import Discriminator, Phase_Generator

from train_redcell_real_unpaired_wdpm import (
    DATASET_PATH,
    PHASE_SCALE,
    RESULT_ROOT,
    WDPMForwardFixedScale,
    append_history,
    count_mat_files,
    gradient_l1,
    make_infinite,
    pcc_tensor,
    report_dataset_range,
    rmse_tensor,
    show_unpaired_monitor,
)


# =============================================================================
# Editable defaults for PyCharm direct run
# =============================================================================

EXPERIMENT = "redcell_real_unpaired_gth_source_freq_identity0817"
KNOWN_SOURCE_H5_PATH = r"D:\cyclegan\gth_source_f.h5"
KNOWN_SOURCE_KEY = "source"

# Loss balancing for real, unpaired, cross-system RBC domains.
# The previous fixed-Nac run showed early phase-cycle convergence but late
# measurement-cycle rebound. These weights reduce over-dominance of the clean
# phase cycle and increase the real-halo physical self-consistency constraint.
# adv = 1.0
# phase = 70.0
# feature_phase = 50.0
# halo = 8.0
# feature_halo = 0.8
ADV_COEFFICIENT = 0.5
PHA_COEFFICIENT = 30.0
FEATURE_PHA_COEFFICIENT = 10.0
INTENSITY_COEFFICIENT = 25.0
FEATURE_INTENSITY_COEFFICIENT = 3.0

# PhaseGAN-inspired frequency consistency, specialized for wDPM halo artifacts.
# It compares the low-/mid-frequency spectral amplitude of A and P(G(A)).
FREQ_HALO_COEFFICIENT = 5.0
FREQ_CUTOFF_RATIO = 0.25

# Clean-domain identity regularization: already halo-free phase should not be
# changed by G. This reduces arbitrary style transfer and phase-amplitude drift.
IDENTITY_COEFFICIENT = 5.0


def _find_first_h5_dataset(h5_obj: h5py.File) -> str:
    keys = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            keys.append(name)

    h5_obj.visititems(visitor)
    if not keys:
        raise ValueError("No dataset found in source h5 file.")
    return keys[0]


def load_known_source_h5(
    h5_path: str | Path,
    key: str | None = KNOWN_SOURCE_KEY,
    normalize_by_absmax: bool = False,
) -> torch.Tensor:
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        dataset_key = key if key is not None else _find_first_h5_dataset(f)
        if dataset_key not in f:
            raise KeyError(f"{dataset_key!r} not found in {h5_path}. Available keys: {list(f.keys())}")
        source = np.asarray(f[dataset_key][()]).squeeze()

    if source.ndim != 2:
        raise ValueError(f"Known source should be a 2D matrix, got shape {source.shape}")

    if np.iscomplexobj(source):
        source = source.astype(np.complex64)
        source_tensor = torch.from_numpy(source)
        if normalize_by_absmax:
            source_tensor = source_tensor / (source_tensor.abs().amax() + 1e-8)
    else:
        source = source.astype(np.float32)
        source_tensor = torch.from_numpy(source)
        if normalize_by_absmax:
            source_tensor = source_tensor / (source_tensor.abs().amax() + 1e-8)

    return source_tensor


def low_frequency_fourier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cutoff_ratio: float = FREQ_CUTOFF_RATIO,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Low-frequency weighted Fourier amplitude consistency.

    This is a wDPM-halo-oriented variant of PhaseGAN's Fourier/FRC idea.
    Halo artifacts primarily disturb low-spatial-frequency phase components, so
    the loss emphasizes low and mid spatial frequencies while avoiding direct
    reliance on paired clean-phase ground truth.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred and target should have the same shape, got {pred.shape} and {target.shape}")

    pred_fft = torch.fft.fftshift(torch.fft.fft2(pred.float(), dim=(-2, -1)), dim=(-2, -1))
    target_fft = torch.fft.fftshift(torch.fft.fft2(target.float(), dim=(-2, -1)), dim=(-2, -1))

    pred_amp = torch.log1p(torch.abs(pred_fft))
    target_amp = torch.log1p(torch.abs(target_fft))

    h, w = pred.shape[-2:]
    yy = torch.linspace(-1.0, 1.0, h, device=pred.device, dtype=pred.dtype).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=pred.device, dtype=pred.dtype).view(1, w)
    rho = torch.sqrt(xx.square() + yy.square())
    weight = torch.exp(-rho.square() / (2 * cutoff_ratio**2 + eps))
    weight = weight / (weight.mean() + eps)
    weight = weight.view(1, 1, h, w)

    return torch.mean(torch.abs(pred_amp - target_amp) * weight)


def main():
    set_seed(0)
    args = parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.phase_normalize = float(PHASE_SCALE)
    args.adv_coefficient = ADV_COEFFICIENT
    args.pha_coefficient = PHA_COEFFICIENT
    args.feature_pha_coefficient = FEATURE_PHA_COEFFICIENT
    args.intensity_coefficient = INTENSITY_COEFFICIENT
    args.feature_intensity_coefficient = FEATURE_INTENSITY_COEFFICIENT

    dataset_path = DATASET_PATH
    saving_path = Path(RESULT_ROOT) / EXPERIMENT
    saving_path.mkdir(parents=True, exist_ok=True)
    (saving_path / "model").mkdir(exist_ok=True)
    (saving_path / "monitor").mkdir(exist_ok=True)

    print(f"[*] Device: {args.device}")
    if torch.cuda.is_available():
        print(f"[*] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[*] Dataset: {dataset_path}")
    print(f"[*] Result:  {saving_path}")
    print(f"[*] Fixed phase scale: {args.phase_normalize} (1.0 means no phase scaling)")
    print(f"[*] Known source: {KNOWN_SOURCE_H5_PATH}::{KNOWN_SOURCE_KEY}")
    print(
        "[*] Loss weights: "
        f"adv={args.adv_coefficient}, "
        f"phase={args.pha_coefficient}, "
        f"feature_phase={args.feature_pha_coefficient}, "
        f"halo={args.intensity_coefficient}, "
        f"feature_halo={args.feature_intensity_coefficient}, "
        f"freq_halo={FREQ_HALO_COEFFICIENT}, "
        f"identity={IDENTITY_COEFFICIENT}"
    )
    report_dataset_range(dataset_path, args.phase_normalize)

    known_source = load_known_source_h5(KNOWN_SOURCE_H5_PATH, key=KNOWN_SOURCE_KEY).to(args.device)
    if torch.is_complex(known_source):
        source_min = float(known_source.abs().amin().item())
        source_max = float(known_source.abs().amax().item())
    else:
        source_min = float(known_source.amin().item())
        source_max = float(known_source.amax().item())
    print(f"[*] Loaded source shape: {tuple(known_source.shape)}, range: {source_min:.6f} to {source_max:.6f}")

    transform = transforms.Compose([transforms.ToTensor()])

    train_halo = QPM_Dataset(
        root=dataset_path,
        data_type=["holo"],
        image_set="train",
        transform=transform,
        ratio=args.train_intensity_ratio,
    )
    train_phase = QPM_Dataset(
        root=dataset_path,
        data_type=["pha"],
        image_set="train",
        transform=transform,
        ratio=args.train_phase_ratio,
    )

    train_halo_loader = DataLoader(train_halo, batch_size=args.batch_size, shuffle=True, drop_last=True)
    train_phase_loader = DataLoader(train_phase, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_holo_count = count_mat_files(dataset_path, "test", "holo")
    test_pha_count = count_mat_files(dataset_path, "test", "pha")
    if test_holo_count > 0 and test_pha_count > 0:
        test_halo = QPM_Dataset(root=dataset_path, data_type=["holo"], image_set="test", transform=transform)
        test_phase = QPM_Dataset(root=dataset_path, data_type=["pha"], image_set="test", transform=transform)
        test_halo_loader = DataLoader(test_halo, batch_size=1, shuffle=False)
        test_phase_loader = DataLoader(test_phase, batch_size=1, shuffle=False)
        print(
            "[*] Unpaired hold-out split detected. It will be used only for qualitative monitor figures, "
            "not paired quantitative metrics."
        )
    else:
        test_halo_loader = None
        test_phase_loader = None
        print("[*] No paired or hold-out test split detected. Monitor figures will use training-domain samples only.")

    halo_iter = make_infinite(train_halo_loader)
    phase_iter = make_infinite(train_phase_loader)

    Propagator = WDPMForwardFixedScale(args).to(args.device)
    Phase_G = Phase_Generator(num_in=1, num_out=1).to(args.device)
    Phase_D = Discriminator().to(args.device)

    op_G = torch.optim.Adam(Phase_G.parameters(), lr=args.lr_gen, betas=(0.5, 0.9))
    op_D = torch.optim.Adam(Phase_D.parameters(), lr=args.lr_disc, betas=(0.5, 0.9))
    lr_scheduler_G = torch.optim.lr_scheduler.StepLR(op_G, step_size=args.lr_decay_epoch, gamma=args.lr_decay_rate)
    lr_scheduler_D = torch.optim.lr_scheduler.StepLR(op_D, step_size=args.lr_decay_epoch, gamma=args.lr_decay_rate)

    criterion_cycle = nn.L1Loss().to(args.device)
    criterion_feature = Loss_feature().to(args.device)

    history_path = saving_path / "training_history.csv"
    loss_sum = {
        "loss_G_adv": 0.0,
        "loss_D": 0.0,
        "loss_cycle_halo": 0.0,
        "loss_cycle_phase": 0.0,
        "loss_feature_halo": 0.0,
        "loss_feature_phase": 0.0,
        "loss_freq_halo": 0.0,
        "loss_identity": 0.0,
    }
    k_d = 1
    start = time.time()

    for it in range(args.iterations):
        Phase_G.train()
        Phase_D.train()

        real_halo, _ = next(halo_iter)
        clean_phase = next(phase_iter)

        real_halo = center_crop(real_halo, args.crop_size).to(args.device).float() / args.phase_normalize
        clean_phase = center_crop(clean_phase, args.crop_size).to(args.device).float() / args.phase_normalize

        # Cycle 1: real halo -> clean phase -> halo using measured source.
        pred_clean = Phase_G(real_halo)
        recon_halo = Propagator(pred_clean, known_source, source_type="source").float()

        # Cycle 2: clean phase -> halo using measured source -> clean phase.
        synth_halo = Propagator(clean_phase, known_source, source_type="source").float()
        rec_clean = Phase_G(synth_halo)

        ave_d = 0.0
        for _ in range(k_d):
            op_D.zero_grad(set_to_none=True)
            real_D = Phase_D(clean_phase)
            fake_D = Phase_D(pred_clean.detach())
            loss_D = Adversarial_loss_D(real_D, fake_D)
            loss_D.backward()
            op_D.step()
            ave_d += float(loss_D.item()) / k_d

        op_G.zero_grad(set_to_none=True)
        fake_G = Phase_D(pred_clean)
        loss_G_adv = args.adv_coefficient * Adversarial_loss_G(fake_G)

        identity_clean = Phase_G(clean_phase)
        loss_cycle_phase = args.pha_coefficient * criterion_cycle(rec_clean, clean_phase)
        loss_feature_phase = args.feature_pha_coefficient * criterion_feature(rec_clean, clean_phase)
        loss_cycle_halo = args.intensity_coefficient * criterion_cycle(recon_halo, real_halo)
        loss_feature_halo = args.feature_intensity_coefficient * criterion_feature(recon_halo, real_halo)
        loss_freq_halo = FREQ_HALO_COEFFICIENT * low_frequency_fourier_loss(
            recon_halo,
            real_halo,
            cutoff_ratio=FREQ_CUTOFF_RATIO,
        )
        loss_identity = IDENTITY_COEFFICIENT * criterion_cycle(identity_clean, clean_phase)

        loss_G = (
            loss_G_adv
            + loss_cycle_phase
            + loss_feature_phase
            + loss_cycle_halo
            + loss_feature_halo
            + loss_freq_halo
            + loss_identity
        )

        if torch.isnan(loss_G) or torch.isnan(loss_D):
            print(f"[!] NaN detected at iteration {it + 1}. Stop training.")
            break

        loss_G.backward()
        op_G.step()

        loss_sum["loss_G_adv"] += float(loss_G_adv.item())
        loss_sum["loss_D"] += ave_d
        loss_sum["loss_cycle_halo"] += float(loss_cycle_halo.item())
        loss_sum["loss_cycle_phase"] += float(loss_cycle_phase.item())
        loss_sum["loss_feature_halo"] += float(loss_feature_halo.item())
        loss_sum["loss_feature_phase"] += float(loss_feature_phase.item())
        loss_sum["loss_freq_halo"] += float(loss_freq_halo.item())
        loss_sum["loss_identity"] += float(loss_identity.item())

        if (it + 1) % args.chk_iter == 0:
            lr_G = lr_scheduler_G.optimizer.param_groups[0]["lr"]
            lr_D = lr_scheduler_D.optimizer.param_groups[0]["lr"]
            row = {
                "iteration": it + 1,
                "lr_G": lr_G,
                "lr_D": lr_D,
                "elapsed_sec": round(time.time() - start, 3),
            }
            row.update({k: round(v / args.chk_iter, 6) for k, v in loss_sum.items()})
            with torch.no_grad():
                row.update(
                    {
                        "metric_halo_rmse": round(float(rmse_tensor(recon_halo, real_halo).item()), 6),
                        "metric_halo_pcc": round(float(pcc_tensor(recon_halo, real_halo).item()), 6),
                        "metric_phase_rmse": round(float(rmse_tensor(rec_clean, clean_phase).item()), 6),
                        "metric_phase_pcc": round(float(pcc_tensor(rec_clean, clean_phase).item()), 6),
                        "metric_identity_rmse": round(float(rmse_tensor(identity_clean, clean_phase).item()), 6),
                        "metric_freq_halo": round(
                            float(low_frequency_fourier_loss(recon_halo, real_halo, cutoff_ratio=FREQ_CUTOFF_RATIO).item()),
                            6,
                        ),
                        "pred_clean_mean": round(float(pred_clean.mean().item()), 6),
                        "pred_clean_std": round(float(pred_clean.std().item()), 6),
                        "pred_clean_grad_l1": round(float(gradient_l1(pred_clean).item()), 6),
                    }
                )
            append_history(history_path, row)
            print(row)
            for k in loss_sum:
                loss_sum[k] = 0.0
            lr_scheduler_G.step()
            lr_scheduler_D.step()

        if (it + 1) % args.model_chk_iter == 0:
            Phase_G.eval()
            with torch.no_grad():
                if test_halo_loader is not None and test_phase_loader is not None:
                    vis_halo, _ = next(iter(test_halo_loader))
                    vis_phase = next(iter(test_phase_loader))
                else:
                    vis_halo, _ = next(iter(train_halo_loader))
                    vis_phase = next(iter(train_phase_loader))
                    vis_halo = vis_halo[:1]
                    vis_phase = vis_phase[:1]

                vis_halo = center_crop(vis_halo, args.crop_size).to(args.device).float() / args.phase_normalize
                vis_phase = center_crop(vis_phase, args.crop_size).to(args.device).float() / args.phase_normalize
                vis_pred_clean = Phase_G(vis_halo)
                vis_recon_halo = Propagator(vis_pred_clean, known_source, source_type="source").float()
                vis_synth_halo = Propagator(vis_phase, known_source, source_type="source").float()
                vis_rec_clean = Phase_G(vis_synth_halo)

                show_unpaired_monitor(
                    saving_path / "monitor" / f"iter_{it + 1:06d}.png",
                    (vis_halo, vis_pred_clean, vis_recon_halo, vis_phase, vis_synth_halo, vis_rec_clean),
                    phase_scale=args.phase_normalize,
                )

            torch.save(Phase_G.state_dict(), saving_path / "model" / f"Phase_G_iter_{it + 1:06d}.pth")
            torch.save(Phase_D.state_dict(), saving_path / "model" / f"Phase_D_iter_{it + 1:06d}.pth")

    torch.save(Phase_G.state_dict(), saving_path / "model" / "Phase_G_latest.pth")
    torch.save(Phase_D.state_dict(), saving_path / "model" / "Phase_D_latest.pth")
    print(f"[*] Training finished. Results saved to {saving_path}")

    plot_script = Path(__file__).with_name("plot_redcell_training_curves.py")
    if history_path.exists() and plot_script.exists():
        try:
            print("[*] Generating training-monitoring curves...")
            subprocess.run([sys.executable, str(plot_script), str(saving_path)], check=True)
        except Exception as exc:
            print(f"[!] Curve generation failed: {exc}")
            print(f"    You can run manually: {sys.executable} {plot_script} {saving_path}")


if __name__ == "__main__":
    main()
