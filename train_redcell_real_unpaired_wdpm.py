"""
Train a physics-informed unpaired wDPM halo-correction model on real RBC domains.

Compared with train0716_nac067.py:
    - Domain A is real halo-degraded RBC phase from the local wDPM system.
    - Domain B is clean RBC phase from the FMGAN dataset.
    - No paired metric is reported because the two domains come from different
      optical systems and do not contain registered halo/clean pairs.
    - The wDPM forward path returns a fixed-scale raw phase output rather than
      sample-wise min-max normalized output.

Run directly in PyCharm after generating the dataset:
    python generator_redcell_real_unpaired.py
    python train_redcell_real_unpaired_wdpm.py
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from function.functions import center_crop, set_seed
from function.loss_function import Adversarial_loss_D, Adversarial_loss_G, Loss_feature
from model.data_reading import QPM_Dataset
from model.initial_parameter import parse_args
from model.network_architecture import Discriminator, Phase_Generator
from model.physical_model import WDPM_Forward_Model


# =============================================================================
# Editable defaults for PyCharm direct run
# =============================================================================

DATASET_PATH = r"D:\cyclegan\dataset\redcell_real_unpaired_wdpm0814"
RESULT_ROOT = r"D:\cyclegan\result"
EXPERIMENT = "redcell_real_unpaired_fixed_wdpm_freq_identity0818"

FIXED_NAC = 0.067

# Use the same loss construction and weights as the measured-source experiment.
# This keeps source model as the main experimental variable:
#   fixed Gaussian Nac=0.067 vs measured source from gth_source_f.h5.
ADV_COEFFICIENT = 0.5
PHA_COEFFICIENT = 30.0
FEATURE_PHA_COEFFICIENT = 10.0
INTENSITY_COEFFICIENT = 25.0
FEATURE_INTENSITY_COEFFICIENT = 3.0
FREQ_HALO_COEFFICIENT = 5.0
FREQ_CUTOFF_RATIO = 0.25
IDENTITY_COEFFICIENT = 5.0

# Fixed global scale used only when an explicit physical unit conversion or
# numerical conditioning is desired. The current real-RBC experiment keeps the
# exported phase values unchanged during training; therefore the default is 1.0.
# Do NOT use sample-wise min-max normalization for this experiment.
PHASE_SCALE = 1.0

# If the generated dataset keeps halo values in 0-255 display units, do not train
# before converting them into physical radians using generator_redcell_real_unpaired.py.
WARN_IF_HALO_RANGE_EXCEEDS = 20.0


class WDPMForwardFixedScale(WDPM_Forward_Model):
    """Same wDPM physics as WDPM_Forward_Model, but without per-image min-max output normalization.

    Input and output are in network units. Physical phase in radians is obtained by
    multiplying input by self.phase_normalize. When PHASE_SCALE=1.0, this is an
    identity operation and the returned halo phase remains in the original phase
    unit used by the dataset.
    """

    def forward(self, pred: torch.Tensor, source_param: torch.Tensor, source_type: str = "nac") -> torch.Tensor:
        original_size = pred.shape[-2:]
        batch_size = pred.shape[0]
        device = pred.device
        dtype = pred.dtype

        if source_type == "nac":
            source_f = self._source_f_from_nac(
                source_param,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
            source = self._source_from_source_f(source_f)
        elif source_type == "source_f":
            source_f = self._prepare_source_f(
                source_param,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
            source = self._source_from_source_f(source_f)
        elif source_type == "source":
            source = self._prepare_source(
                source_param,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"source_type should be 'nac', 'source_f', or 'source', got {source_type}")

        zero_expanded = self.zero.to(device=device).unsqueeze(0)
        hi = torch.conj(source) * zero_expanded

        H = torch.fft.fftshift(torch.fft.fft2(hi, dim=(-2, -1)), dim=(-2, -1)).unsqueeze(1)

        pred_physical = pred * self.phase_normalize
        phi1 = F.interpolate(pred_physical, size=(self.Nx, self.Ny), mode="bilinear", align_corners=False)

        U_phi1 = torch.exp(1j * phi1)
        U_phi2_spectrum = torch.fft.fftshift(torch.fft.fft2(U_phi1, dim=(-2, -1)), dim=(-2, -1)) * H
        U_phi2 = torch.fft.ifft2(torch.fft.ifftshift(U_phi2_spectrum, dim=(-2, -1)), dim=(-2, -1))

        phi2_wrapped = torch.fft.fftshift(torch.angle(U_phi2), dim=(-2, -1))
        phi2 = self.ls_unwrapper(phi2_wrapped)
        phi3 = phi1 - phi2

        output = F.interpolate(phi3, size=original_size, mode="bilinear", align_corners=False)
        return output / self.phase_normalize


def add_colorbar(fig, ax, im, width="3%", pad=0.03):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=width, pad=pad)
    fig.colorbar(im, cax=cax)


def tensor_to_numpy(x: torch.Tensor, scale: float = 1.0) -> np.ndarray:
    return (x.detach().cpu().squeeze().numpy() * scale).astype(np.float32)


def show_unpaired_monitor(save_path: Path, data, phase_scale: float):
    real_halo, pred_clean, recon_halo, clean_phase, synth_halo, rec_clean = data

    titles = [
        "A: real wDPM halo",
        "G(A): recovered clean phase",
        "P(G(A)): regenerated halo",
        "B: clean RBC phase",
        "P(B): synthetic halo",
        "G(P(B)): cycle phase",
    ]
    images = [
        tensor_to_numpy(real_halo, phase_scale),
        tensor_to_numpy(pred_clean, phase_scale),
        tensor_to_numpy(recon_halo, phase_scale),
        tensor_to_numpy(clean_phase, phase_scale),
        tensor_to_numpy(synth_halo, phase_scale),
        tensor_to_numpy(rec_clean, phase_scale),
    ]

    fig = plt.figure(figsize=(16, 7), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig)
    for i, (title, img) in enumerate(zip(titles, images)):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        im = ax.imshow(img, cmap="hot")
        ax.set_title(title)
        ax.axis("off")
        add_colorbar(fig, ax, im)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def append_history(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def rmse_tensor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean((a - b) ** 2))


def pcc_tensor(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a_flat = a.reshape(a.shape[0], -1)
    b_flat = b.reshape(b.shape[0], -1)
    a_center = a_flat - a_flat.mean(dim=1, keepdim=True)
    b_center = b_flat - b_flat.mean(dim=1, keepdim=True)
    numerator = torch.sum(a_center * b_center, dim=1)
    denominator = torch.sqrt(torch.sum(a_center ** 2, dim=1) * torch.sum(b_center ** 2, dim=1) + eps)
    return torch.mean(numerator / denominator)


def gradient_l1(x: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(x[..., :, 1:] - x[..., :, :-1]).mean()
    dy = torch.abs(x[..., 1:, :] - x[..., :-1, :]).mean()
    return dx + dy


def low_frequency_fourier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cutoff_ratio: float = FREQ_CUTOFF_RATIO,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Low-frequency weighted Fourier amplitude consistency for A and P(G(A))."""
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


def make_infinite(loader):
    while True:
        for batch in loader:
            yield batch


def count_mat_files(dataset_path: str, split: str, domain: str) -> int:
    folder = Path(dataset_path) / split / domain
    if not folder.exists():
        return 0
    return len(list(folder.glob("*.mat")))


def report_dataset_range(dataset_path: str, phase_scale: float):
    import scipy.io as sio

    holo_files = sorted((Path(dataset_path) / "train" / "holo").glob("*.mat"))[:32]
    pha_files = sorted((Path(dataset_path) / "train" / "pha").glob("*.mat"))[:32]

    def collect(files, key):
        values = []
        for f in files:
            arr = np.asarray(sio.loadmat(f)[key]).astype(np.float32)
            values.append((float(arr.min()), float(arr.max()), float(arr.mean())))
        return values

    holo_stats = collect(holo_files, "holo")
    pha_stats = collect(pha_files, "pha")
    if holo_stats:
        hmin = min(v[0] for v in holo_stats)
        hmax = max(v[1] for v in holo_stats)
        print(f"[*] Sampled train/holo raw range: {hmin:.4f} to {hmax:.4f}; network range after /scale: {hmin/phase_scale:.4f} to {hmax/phase_scale:.4f}")
        if max(abs(hmin), abs(hmax)) > WARN_IF_HALO_RANGE_EXCEEDS:
            print("[!] WARNING: halo values are much larger than typical phase radians.")
            print("    The H5 files may be 0-255 display-coded phase maps. Consider rerunning")
            print("    generator_redcell_real_unpaired.py with a physically justified --halo_scale.")
    if pha_stats:
        pmin = min(v[0] for v in pha_stats)
        pmax = max(v[1] for v in pha_stats)
        print(f"[*] Sampled train/pha raw range:  {pmin:.4f} to {pmax:.4f}; network range after /scale: {pmin/phase_scale:.4f} to {pmax/phase_scale:.4f}")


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
    print(f"[*] Fixed Gaussian source: Nac={FIXED_NAC}")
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
        print(
            "[*] No paired or hold-out test split detected. Monitor figures will use training-domain samples only."
        )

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

    fixed_nac = torch.tensor([FIXED_NAC], dtype=torch.float32, device=args.device)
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

        # Cycle 1: real halo -> clean phase -> halo
        pred_clean = Phase_G(real_halo)
        recon_halo = Propagator(pred_clean, fixed_nac, source_type="nac").float()

        # Cycle 2: clean phase -> halo via physics -> clean phase
        synth_halo = Propagator(clean_phase, fixed_nac, source_type="nac").float()
        rec_clean = Phase_G(synth_halo)

        # Discriminator: clean phase domain only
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
                vis_recon_halo = Propagator(vis_pred_clean, fixed_nac, source_type="nac").float()
                vis_synth_halo = Propagator(vis_phase, fixed_nac, source_type="nac").float()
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
