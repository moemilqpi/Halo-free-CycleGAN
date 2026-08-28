#==============================================================================
# PC-HFSSN-style self-supervised baseline for WDPM/QPI halo-free phase recovery.
#
# This script implements a physics-constrained self-supervised U-Net baseline
# inspired by:
#   "Halo-free quantitative phase imaging via physics-constrained
#    self-supervised network", JBO 31(7), 076503 (2026).
#
# It is intended as a baseline distinct from:
#   1) paired supervised U-Net
#   2) unpaired data-driven CycleGAN
#   3) the proposed physics-informed cycle-consistent WDPM model
#
# Training supervision:
#   - uses only the halo-contaminated measurement domain: train/holo/*.mat
#   - does NOT use train/pha labels during optimization
#   - the paired test set is used only for objective evaluation
#
# Training objective:
#   x_h                         : measured/simulated halo-contaminated phase in raw phase scale
#   G(x_h) = phi_hat             : predicted halo-free phase in raw phase scale
#   P(phi_hat; Nac=0.067)        : WDPM-regenerated raw halo phase
#   Default loss for FashionMNIST:
#   L = L_recon(P(G(x_h)), x_h) + L_feature + L_SSIM + L_TV
#
# Expected dataset layout:
#   D:/cyclegan/dataset/fashion_mnist_cyclegan_raw_phase_train0716/
#       train/holo/*.mat    key: "holo"    24,000 raw-phase samples
#       test/holo/*.mat     key: "holo"    100 raw-phase paired samples
#       test/pha/*.mat      key: "pha"     100 raw-phase paired samples, evaluation only
#==============================================================================

import argparse
import os
import time
from math import pi

import numpy as np
import scipy.io as sio
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from model.physical_model import WDPM_Forward_Model
from function.loss_function import Loss_feature
from function.metric_function import rmse, calculate_pcc
from function.functions import center_crop, make_path, set_seed


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
def decode_matlab_string(value):
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.dtype.kind in {"U", "S"}:
        return "".join(arr.astype(str).ravel()).strip()
    return None


class HoloOnlyQPMDataset(Dataset):
    """Halo-only training dataset for self-supervised learning."""

    def __init__(self, root, image_set="train", max_samples=None, require_raw_holo=True):
        self.root = root
        self.image_set = image_set
        self.transform = transforms.ToTensor()
        self.require_raw_holo = require_raw_holo

        self.holo_dir = os.path.join(root, image_set, "holo")
        self.holo_files = sorted([f for f in os.listdir(self.holo_dir) if f.endswith(".mat")])

        if len(self.holo_files) == 0:
            raise RuntimeError(f"No .mat files found in {self.holo_dir}")

        if max_samples is not None:
            self.holo_files = self.holo_files[: int(max_samples)]

        self._validate_holo_scale()

    def _validate_holo_scale(self):
        first_path = os.path.join(self.holo_dir, self.holo_files[0])
        first_mat = sio.loadmat(first_path)
        holo = first_mat["holo"].astype(np.float32)
        scale_flag = decode_matlab_string(first_mat.get("holo_output_scale"))

        wrap_guard = first_mat.get("wdpm_wrap_guard")
        if wrap_guard is not None and int(np.asarray(wrap_guard).ravel()[0]) != 0 and self.require_raw_holo:
            raise RuntimeError(
                f"PC-HFSSN train0716-comparable baseline requires WDPM data without wrap guard, "
                f"but {first_path} has wdpm_wrap_guard={int(np.asarray(wrap_guard).ravel()[0])}."
            )

        if scale_flag is not None and scale_flag != "raw_phase" and self.require_raw_holo:
            raise RuntimeError(
                f"PC-HFSSN requires raw-phase holo data, but {first_path} "
                f"has holo_output_scale='{scale_flag}'."
            )

        if scale_flag is None and self.require_raw_holo:
            holo_min = float(np.nanmin(holo))
            holo_max = float(np.nanmax(holo))
            if holo_min >= -1e-6 and holo_max <= 1.0 + 1e-6:
                raise RuntimeError(
                    "The selected dataset appears to contain 0-1 normalized holo data "
                    f"(first sample range [{holo_min:.6g}, {holo_max:.6g}]). "
                    "Regenerate raw PC-HFSSN data with generator_fashion_mnist.py "
                    "or set --no-require_raw_holo only for an explicit normalized-domain ablation."
                )

    def __len__(self):
        return len(self.holo_files)

    def __getitem__(self, index):
        path = os.path.join(self.holo_dir, self.holo_files[index])
        holo = sio.loadmat(path)["holo"].astype(np.float32)
        return self.transform(holo)


class PairedQPMTestDataset(Dataset):
    """Paired test set. Used only for evaluation, never for training."""

    def __init__(self, root, image_set="test", require_raw_holo=True):
        self.root = root
        self.image_set = image_set
        self.transform = transforms.ToTensor()
        self.require_raw_holo = require_raw_holo

        self.holo_dir = os.path.join(root, image_set, "holo")
        self.pha_dir = os.path.join(root, image_set, "pha")
        self.holo_files = sorted([f for f in os.listdir(self.holo_dir) if f.endswith(".mat")])
        self.pha_files = sorted([f for f in os.listdir(self.pha_dir) if f.endswith(".mat")])

        if len(self.holo_files) == 0:
            raise RuntimeError(f"No .mat files found in {self.holo_dir}")
        if len(self.pha_files) == 0:
            raise RuntimeError(f"No .mat files found in {self.pha_dir}")
        if len(self.holo_files) != len(self.pha_files):
            raise RuntimeError(
                f"Paired evaluation requires equal file counts, got "
                f"{len(self.holo_files)} holo and {len(self.pha_files)} pha."
            )
        self._validate_holo_scale()

    def _validate_holo_scale(self):
        first_path = os.path.join(self.holo_dir, self.holo_files[0])
        first_mat = sio.loadmat(first_path)
        holo = first_mat["holo"].astype(np.float32)
        scale_flag = decode_matlab_string(first_mat.get("holo_output_scale"))

        wrap_guard = first_mat.get("wdpm_wrap_guard")
        if wrap_guard is not None and int(np.asarray(wrap_guard).ravel()[0]) != 0 and self.require_raw_holo:
            raise RuntimeError(
                f"PC-HFSSN train0716-comparable baseline requires WDPM data without wrap guard, "
                f"but {first_path} has wdpm_wrap_guard={int(np.asarray(wrap_guard).ravel()[0])}."
            )

        if scale_flag is not None and scale_flag != "raw_phase" and self.require_raw_holo:
            raise RuntimeError(
                f"PC-HFSSN requires raw-phase holo data, but {first_path} "
                f"has holo_output_scale='{scale_flag}'."
            )

        if scale_flag is None and self.require_raw_holo:
            holo_min = float(np.nanmin(holo))
            holo_max = float(np.nanmax(holo))
            if holo_min >= -1e-6 and holo_max <= 1.0 + 1e-6:
                raise RuntimeError(
                    "The selected test set appears to contain 0-1 normalized holo data "
                    f"(first sample range [{holo_min:.6g}, {holo_max:.6g}]). "
                    "Use the raw-phase PC-HFSSN dataset for this baseline."
                )

    def __len__(self):
        return len(self.holo_files)

    def __getitem__(self, index):
        holo_path = os.path.join(self.holo_dir, self.holo_files[index])
        pha_path = os.path.join(self.pha_dir, self.pha_files[index])

        holo = sio.loadmat(holo_path)["holo"].astype(np.float32)
        pha = sio.loadmat(pha_path)["pha"].astype(np.float32)

        holo = self.transform(holo)
        pha = self.transform(pha)
        return holo, pha


# -----------------------------------------------------------------------------
# Lightweight U-Net inverse network
# -----------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class PCHFSSNUNet(nn.Module):
    """U-Net used by the physics-constrained self-supervised baseline."""

    def __init__(self, in_channels=1, out_channels=1, base_channels=32, output_activation="relu"):
        super().__init__()
        c = base_channels
        self.output_activation = output_activation

        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 16)

        self.up1 = Up(c * 16, c * 8, c * 8)
        self.up2 = Up(c * 8, c * 4, c * 4)
        self.up3 = Up(c * 4, c * 2, c * 2)
        self.up4 = Up(c * 2, c, c)
        self.outc = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.outc(x)

        if self.output_activation == "sigmoid":
            x = torch.sigmoid(x)
        elif self.output_activation == "relu":
            x = torch.relu(x)
        elif self.output_activation == "none":
            pass
        else:
            raise ValueError(f"Unknown output_activation: {self.output_activation}")
        return x


# -----------------------------------------------------------------------------
# Losses and visualization
# -----------------------------------------------------------------------------
def total_variation_loss(x):
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    return dx + dy


def tensor_center_crop(tensor, size):
    _, _, height, width = tensor.shape
    start_y = (height - size) // 2
    start_x = (width - size) // 2
    return tensor[:, :, start_y:start_y + size, start_x:start_x + size]


def differentiable_ssim_loss(x, y, window_size=11, eps=1e-8):
    """Return 1 - SSIM using an average-pooling local window."""
    data_range = (torch.max(x.detach()) - torch.min(x.detach())).clamp_min(eps)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    pad = window_size // 2
    mu_x = torch.nn.functional.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = torch.nn.functional.avg_pool2d(y, window_size, stride=1, padding=pad)
    sigma_x = torch.nn.functional.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = torch.nn.functional.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = torch.nn.functional.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + eps
    )
    return 1.0 - ssim_map.mean()


def ordinary_physics_loss(
    pred_phase_rad,
    input_phi,
    propagator,
    fixed_nac,
    criterion_recon,
    criterion_feature,
    lambda_phys=1.0,
    lambda_feature=0.1,
    lambda_ssim=0.1,
    lambda_tv=0.001,
):
    """
    Full-field self-supervised physics loss for generic phase distributions.

    This is intentionally simpler than the original PC-HFSSN microsphere/RBC
    loss. It avoids center-only and edge-mask assumptions, which are not valid
    for FashionMNIST-like phase objects.
    """
    _, _, reconstructed_measured = wdpm_forward_components(
        propagator,
        pred_phase_rad,
        fixed_nac,
    )

    loss_recon = lambda_phys * criterion_recon(reconstructed_measured, input_phi)
    loss_feature = lambda_feature * criterion_feature(reconstructed_measured, input_phi)
    loss_ssim = lambda_ssim * differentiable_ssim_loss(reconstructed_measured, input_phi)
    loss_tv = lambda_tv * total_variation_loss(pred_phase_rad)
    loss_total = loss_recon + loss_feature + loss_ssim + loss_tv

    return {
        "loss_total": loss_total,
        "loss_recon": loss_recon,
        "loss_feature": loss_feature,
        "loss_ssim": loss_ssim,
        "loss_tv": loss_tv,
        "reconstructed_measured": reconstructed_measured,
    }


def generate_freq_grid(nx, ny, dpix_m, device):
    umax = 1.0 / (2.0 * dpix_m)
    du = 1.0 / (dpix_m * nx)
    u = torch.linspace(-umax, umax - du, nx, dtype=torch.float32, device=device)
    v = torch.linspace(-umax, umax - du, ny, dtype=torch.float32, device=device)
    return torch.meshgrid(u, v, indexing="ij")


def hb_filter_pt(u, v, lc, angle):
    theta = torch.deg2rad(torch.tensor(angle, dtype=torch.float32, device=u.device))
    u_t = u * torch.cos(theta) + v * torch.sin(theta)
    return torch.where(u_t.abs() >= 1.0 / lc, torch.full_like(u_t, 1.0 / lc), u_t.abs())


def hilbert_phase_pt(phs, u, v, lc=2.0, theta=(0, 45, 90, 135)):
    ft_phs = torch.fft.fftshift(torch.fft.fft2(phs, dim=(-2, -1)), dim=(-2, -1))
    candidates = [phs]
    for angle in theta:
        filt = hb_filter_pt(u, v, lc, angle).view(1, 1, *u.shape)
        filtered = ft_phs * filt
        ifft = torch.fft.ifft2(torch.fft.ifftshift(filtered, dim=(-2, -1)), dim=(-2, -1))
        candidates.append(ifft.imag)
    stacked = torch.stack(candidates, dim=-1)
    return torch.max(stacked, dim=-1).values


def wdpm_forward_components(propagator, pred_phase_rad, fixed_nac):
    """
    Raw-phase WDPM forward pass aligned with train0716_nac067.py /
    model.physical_model.WDPM_Forward_Model.

    Unlike WDPM_Forward_Model.forward in model/physical_model.py, this helper
    does NOT min-max normalize the final halo phase and does NOT multiply the
    input by phase_normalize. The network output is already in radians.

    IMPORTANT:
    No wrap-guard / iterative phase scaling is used here. The 10-step scaling
    loop in older dataset generators was only an engineering safeguard during
    synthetic data generation and is not part of the train0716 physical layer.
    """
    original_size = pred_phase_rad.shape[-2:]
    batch_size = pred_phase_rad.shape[0]
    device = pred_phase_rad.device
    dtype = pred_phase_rad.dtype

    source_f = propagator._source_f_from_nac(
        fixed_nac,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    source = propagator._source_from_source_f(source_f)
    zero_expanded = propagator.zero.to(device=device).unsqueeze(0)
    hi = torch.conj(source) * zero_expanded
    h_transfer = torch.fft.fftshift(
        torch.fft.fft2(hi, dim=(-2, -1)),
        dim=(-2, -1),
    ).unsqueeze(1)

    phi1 = torch.nn.functional.interpolate(
        pred_phase_rad,
        size=(propagator.Nx, propagator.Ny),
        mode="bilinear",
        align_corners=False,
    )
    u_phi1 = torch.exp(1j * phi1)
    u_phi2_spectrum = torch.fft.fftshift(
        torch.fft.fft2(u_phi1, dim=(-2, -1)),
        dim=(-2, -1),
    ) * h_transfer
    u_phi2 = torch.fft.ifft2(
        torch.fft.ifftshift(u_phi2_spectrum, dim=(-2, -1)),
        dim=(-2, -1),
    )
    phi2_wrapped = torch.fft.fftshift(torch.angle(u_phi2), dim=(-2, -1))
    phi2 = propagator.ls_unwrapper(phi2_wrapped)

    phi3 = phi1 - phi2

    phi3 = torch.nn.functional.interpolate(
        phi3,
        size=original_size,
        mode="bilinear",
        align_corners=False,
    )
    phi1 = torch.nn.functional.interpolate(
        phi1,
        size=original_size,
        mode="bilinear",
        align_corners=False,
    )
    phi2 = torch.nn.functional.interpolate(
        phi2,
        size=original_size,
        mode="bilinear",
        align_corners=False,
    )

    return phi1, phi2, phi3


class LegacyPCHFSSNLoss(nn.Module):
    """
    Adapted implementation of the original PC-HFSSN-style loss from the user's
    previous main.py. All variables are kept in raw phase scale.
    """

    def __init__(
        self,
        propagator,
        fixed_nac,
        crop_size=75,
        edge_threshold=1e-6,
        phase_normalize=pi,
    ):
        super().__init__()
        self.propagator = propagator
        self.register_buffer("fixed_nac", fixed_nac.detach().clone().float())
        self.crop_size = crop_size
        self.edge_threshold = edge_threshold
        self.phase_normalize = phase_normalize
        self.criterion = nn.MSELoss()

    def forward(self, pred_phase_rad, input_phi):
        phi1, phi2, phi3 = wdpm_forward_components(
            self.propagator,
            pred_phase_rad,
            self.fixed_nac,
        )

        _, _, height, width = input_phi.shape
        u, v = generate_freq_grid(
            height,
            width,
            dpix_m=2.5 / 40,
            device=input_phi.device,
        )
        with torch.no_grad():
            input_phi_hb = hilbert_phase_pt(input_phi, u, v)
            edge = (input_phi_hb <= self.edge_threshold).float()

        crop_input = tensor_center_crop(input_phi, self.crop_size)
        crop_phi3 = tensor_center_crop(phi3, self.crop_size)
        ssim_value_crop = differentiable_ssim_loss(crop_input, crop_phi3)

        tv_loss = total_variation_loss(phi1)
        tv_loss2 = total_variation_loss(phi3)

        loss_edge = 1e-3 * self.criterion(input_phi * edge, phi3 * edge)
        loss_center = self.criterion(crop_input, crop_phi3)
        loss_ssim = 0.1 * ssim_value_crop
        loss_tv = 0.05 * (tv_loss + tv_loss2)
        loss_phi2_positive = 0.01 * torch.mean(torch.relu(1e-6 - (phi2 * edge)))
        loss_phi2_phi1_order = 0.01 * torch.mean(torch.relu(torch.mean(phi2 * edge - phi1 * edge)))

        loss = (
            loss_edge
            + loss_center
            + loss_ssim
            + loss_tv
            + loss_phi2_positive
            + loss_phi2_phi1_order
        )

        return {
            "loss_total": loss,
            "loss_edge": loss_edge,
            "loss_center": loss_center,
            "loss_ssim": loss_ssim,
            "loss_tv": loss_tv,
            "loss_phi2_positive": loss_phi2_positive,
            "loss_phi2_phi1_order": loss_phi2_phi1_order,
            "reconstructed_measured": phi3,
        }


def add_colorbar(fig, ax, im, width="3%", pad=0.03):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=width, pad=pad)
    fig.colorbar(im, cax=cax)


def show_pc_hfssn_result(save_path, measured, target_phase, pred_phase, physics_recon, metrics):
    psnr_pha, ssim_pha, rmse_pha, pcc_pha, phys_rmse = metrics

    fig = plt.figure(figsize=(16, 4), constrained_layout=True)
    gs = GridSpec(1, 4, figure=fig)

    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(measured, cmap="gray")
    ax1.set_title("Measurement (Input)")
    ax1.axis("off")
    add_colorbar(fig, ax1, im1)

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(target_phase, cmap="hot")
    ax2.set_title("Phase (GT, eval only)")
    ax2.axis("off")
    add_colorbar(fig, ax2, im2)

    ax3 = fig.add_subplot(gs[0, 2])
    title = (
        "Phase (PC-HFSSN)\n"
        f"PSNR: {psnr_pha:.2f}  SSIM: {ssim_pha:.2f}\n"
        f"RMSE: {rmse_pha:.4f}  PCC: {pcc_pha:.2f}"
    )
    im3 = ax3.imshow(pred_phase, cmap="hot")
    ax3.set_title(title)
    ax3.axis("off")
    add_colorbar(fig, ax3, im3)

    ax4 = fig.add_subplot(gs[0, 3])
    im4 = ax4.imshow(physics_recon, cmap="gray")
    ax4.set_title(f"WDPM(G(x))\nphys RMSE: {phys_rmse:.4f}")
    ax4.axis("off")
    add_colorbar(fig, ax4, im4)

    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_pc_hfssn_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default=r"D:\cyclegan\dataset\fashion_mnist_cyclegan_raw_phase")
    parser.add_argument("--result_root", type=str, default=r"D:\cyclegan\result")
    parser.add_argument("--experiment", type=str, default="baseline_pc_hfssn_self_supervised_fashion_mnist0810")
    parser.add_argument("--train_holo_samples", type=int, default=24000)
    parser.add_argument("--require_raw_holo", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=150000)
    parser.add_argument("--chk_iter", type=int, default=1500)
    parser.add_argument("--model_chk_iter", type=int, default=1500)

    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr_decay_epoch", type=int, default=50)
    parser.add_argument("--lr_decay_rate", type=float, default=0.5)
    parser.add_argument("--phase_normalize", type=float, default=pi)
    parser.add_argument("--fixed_nac", type=float, default=0.067)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument(
        "--output_activation",
        type=str,
        default="relu",
        choices=["relu", "sigmoid", "none"],
        help="Use relu for raw non-negative phase output. Sigmoid is only for normalized-domain ablations.",
    )

    # Ordinary full-field physics loss for FashionMNIST. These weights are
    # deliberately milder than the old microsphere/RBC loss to avoid forcing a
    # center-object prior onto arbitrary FashionMNIST shapes.
    parser.add_argument("--lambda_phys", type=float, default=1.0)
    parser.add_argument("--lambda_feature_phys", type=float, default=0.1)
    parser.add_argument("--lambda_ssim", type=float, default=0.1)
    parser.add_argument("--lambda_tv", type=float, default=0.001)
    parser.add_argument("--recon_loss", type=str, default="mse", choices=["mse", "l1"])
    parser.add_argument(
        "--loss_mode",
        type=str,
        default="simple",
        choices=["legacy_pc_hfssn", "simple"],
        help="simple is recommended for FashionMNIST; legacy_pc_hfssn is the original microsphere/RBC-style loss.",
    )
    parser.add_argument("--legacy_crop_size", type=int, default=75)
    parser.add_argument("--legacy_edge_threshold", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_pc_hfssn_args()
    set_seed(args.seed)

    if torch.cuda.is_available():
        print("GPU is available")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU is not available")
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saving_path = os.path.join(args.result_root, args.experiment)

    train_dataset = HoloOnlyQPMDataset(
        root=args.dataset_path,
        image_set="train",
        max_samples=args.train_holo_samples,
        require_raw_holo=args.require_raw_holo,
    )
    test_dataset = PairedQPMTestDataset(
        root=args.dataset_path,
        image_set="test",
        require_raw_holo=args.require_raw_holo,
    )

    print(f"[*] PC-HFSSN self-supervised training dataset: {len(train_dataset)} train/holo samples")
    print(f"[*] Paired test set used for evaluation only: {len(test_dataset)} samples")
    print(f"[*] Fixed WDPM Nac: {args.fixed_nac:.6f}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    train_iter = iter(train_loader)

    model = PCHFSSNUNet(
        base_channels=args.base_channels,
        output_activation=args.output_activation,
    ).to(args.device)
    propagator = WDPM_Forward_Model(args).to(args.device)
    propagator.eval()

    fixed_nac = torch.tensor([args.fixed_nac], dtype=torch.float32, device=args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.9))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_decay_epoch,
        gamma=args.lr_decay_rate,
    )

    if args.recon_loss == "mse":
        criterion_phys = nn.MSELoss().to(args.device)
    else:
        criterion_phys = nn.L1Loss().to(args.device)
    criterion_feature = Loss_feature().to(args.device)
    criterion_legacy = LegacyPCHFSSNLoss(
        propagator=propagator,
        fixed_nac=fixed_nac,
        crop_size=args.legacy_crop_size,
        edge_threshold=args.legacy_edge_threshold,
        phase_normalize=args.phase_normalize,
    ).to(args.device)

    loss_sum_total = 0
    loss_sum_phys = 0
    loss_sum_feature = 0
    loss_sum_tv = 0
    loss_sum_legacy_center = 0
    loss_sum_legacy_ssim = 0
    loss_sum_legacy_edge = 0
    loss_sum_legacy_phi2 = 0
    loss_total_list = []
    loss_phys_list = []
    loss_feature_list = []
    loss_tv_list = []
    loss_legacy_center_list = []
    loss_legacy_ssim_list = []
    loss_legacy_edge_list = []
    loss_legacy_phi2_list = []
    sum_time = 0

    for it in range(args.iterations):
        model.train()

        try:
            measured = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            measured = next(train_iter)

        measured = center_crop(measured, args.crop_size).to(args.device).float()

        start_time = time.time()
        optimizer.zero_grad()

        pred_phase = model(measured)
        if args.loss_mode == "legacy_pc_hfssn":
            legacy_losses = criterion_legacy(pred_phase, measured)
            reconstructed_measured = legacy_losses["reconstructed_measured"].float()
            loss_total = legacy_losses["loss_total"]
            loss_phys = legacy_losses["loss_center"]
            loss_feature = legacy_losses["loss_ssim"]
            loss_tv = legacy_losses["loss_tv"]
            loss_legacy_edge = legacy_losses["loss_edge"]
            loss_legacy_phi2 = (
                legacy_losses["loss_phi2_positive"]
                + legacy_losses["loss_phi2_phi1_order"]
            )
        else:
            simple_losses = ordinary_physics_loss(
                pred_phase_rad=pred_phase,
                input_phi=measured,
                propagator=propagator,
                fixed_nac=fixed_nac,
                criterion_recon=criterion_phys,
                criterion_feature=criterion_feature,
                lambda_phys=args.lambda_phys,
                lambda_feature=args.lambda_feature_phys,
                lambda_ssim=args.lambda_ssim,
                lambda_tv=args.lambda_tv,
            )
            reconstructed_measured = simple_losses["reconstructed_measured"].float()
            loss_total = simple_losses["loss_total"]
            loss_phys = simple_losses["loss_recon"]
            loss_feature = simple_losses["loss_ssim"] + simple_losses["loss_feature"]
            loss_tv = simple_losses["loss_tv"]
            loss_legacy_edge = torch.zeros((), device=args.device)
            loss_legacy_phi2 = torch.zeros((), device=args.device)

        if torch.isnan(loss_total):
            print("NaN detected in PC-HFSSN loss")
            break

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        end_time = time.time()
        loss_sum_total += loss_total.item()
        loss_sum_phys += loss_phys.item()
        loss_sum_feature += loss_feature.item()
        loss_sum_tv += loss_tv.item()
        loss_sum_legacy_edge += loss_legacy_edge.item()
        loss_sum_legacy_center += loss_phys.item()
        loss_sum_legacy_ssim += loss_feature.item()
        loss_sum_legacy_phi2 += loss_legacy_phi2.item()
        sum_time += end_time - start_time

        if (it + 1) % args.chk_iter == 0:
            current_lr = lr_scheduler.optimizer.param_groups[0]["lr"]
            lr_scheduler.step()

            avg_total = round(loss_sum_total / args.chk_iter, 4)
            avg_phys = round(loss_sum_phys / args.chk_iter, 4)
            avg_feature = round(loss_sum_feature / args.chk_iter, 4)
            avg_tv = round(loss_sum_tv / args.chk_iter, 6)
            avg_legacy_edge = round(loss_sum_legacy_edge / args.chk_iter, 6)
            avg_legacy_center = round(loss_sum_legacy_center / args.chk_iter, 6)
            avg_legacy_ssim = round(loss_sum_legacy_ssim / args.chk_iter, 6)
            avg_legacy_phi2 = round(loss_sum_legacy_phi2 / args.chk_iter, 6)
            round_time = format(sum_time, ".2f")

            if args.loss_mode == "legacy_pc_hfssn":
                print(
                    f"[train: {it + 1}/{args.iterations} iter "
                    f"| {(it + 1) / args.chk_iter:.2f} epoch "
                    f"| {round_time} time] : "
                    f"L_total: {avg_total:.6f}, "
                    f"L_center: {avg_legacy_center:.6f}, "
                    f"L_ssim: {avg_legacy_ssim:.6f}, "
                    f"L_edge: {avg_legacy_edge:.6f}, "
                    f"L_tv: {avg_tv:.6f}, "
                    f"L_phi2: {avg_legacy_phi2:.6f}, "
                    f"lr: {current_lr:.6f}"
                )
            else:
                print(
                    f"[train: {it + 1}/{args.iterations} iter "
                    f"| {(it + 1) / args.chk_iter:.2f} epoch "
                    f"| {round_time} time] : "
                    f"L_total: {avg_total:.6f}, "
                    f"L_phys: {avg_phys:.6f}, "
                    f"L_feature_phys: {avg_feature:.6f}, "
                    f"L_tv: {avg_tv:.6f}, "
                    f"lr: {current_lr:.6f}"
                )

            loss_total_list.append(avg_total)
            loss_phys_list.append(avg_phys)
            loss_feature_list.append(avg_feature)
            loss_tv_list.append(avg_tv)
            loss_legacy_edge_list.append(avg_legacy_edge)
            loss_legacy_center_list.append(avg_legacy_center)
            loss_legacy_ssim_list.append(avg_legacy_ssim)
            loss_legacy_phi2_list.append(avg_legacy_phi2)

            loss_sum_total = 0
            loss_sum_phys = 0
            loss_sum_feature = 0
            loss_sum_tv = 0
            loss_sum_legacy_edge = 0
            loss_sum_legacy_center = 0
            loss_sum_legacy_ssim = 0
            loss_sum_legacy_phi2 = 0
            sum_time = 0

            make_path(saving_path)
            make_path(os.path.join(saving_path, "generated"))
            p = os.path.join(saving_path, "generated", "iterations_" + str(it + 1))
            make_path(p)

            save_data = {
                "iteration": it + 1,
                "model_state_dict": model.state_dict(),
                "pc_hfssn_state_dict": model.state_dict(),
                "fixed_nac": fixed_nac.detach().cpu(),
                "fixed_nac_value": args.fixed_nac,
                "loss": {
                    "total_loss": loss_total_list,
                    "physics_loss": loss_phys_list,
                    "feature_physics_loss": loss_feature_list,
                    "tv_loss": loss_tv_list,
                    "legacy_edge_loss": loss_legacy_edge_list,
                    "legacy_center_loss": loss_legacy_center_list,
                    "legacy_ssim_loss": loss_legacy_ssim_list,
                    "legacy_phi2_constraint_loss": loss_legacy_phi2_list,
                },
                "args": args,
                "dataset_path": args.dataset_path,
                "train_holo_samples": len(train_dataset),
                "baseline": "pc_hfssn_self_supervised",
                "training_supervision": "self_supervised_holo_only",
                "loss_mode": args.loss_mode,
            }
            torch.save(save_data, os.path.join(p, "model.pth"))

            if (it + 1) % args.model_chk_iter == 0:
                model.eval()

                sum_psnr_pha = 0
                sum_ssim_pha = 0
                sum_rmse_pha = 0
                sum_pcc_pha = 0
                sum_phys_rmse = 0

                with torch.no_grad():
                    for idx, (test_measured, test_target) in enumerate(test_loader):
                        test_measured = center_crop(test_measured, args.crop_size).to(args.device).float()
                        test_target = center_crop(test_target, args.crop_size).to(args.device).float()

                        test_pred = model(test_measured)
                        test_recon = wdpm_forward_components(
                            propagator,
                            test_pred,
                            fixed_nac,
                        )[-1].float()

                        measured_np = test_measured.cpu().numpy()[0][0]
                        target_np = test_target.cpu().numpy()[0][0]
                        pred_np = test_pred.cpu().numpy()[0][0]
                        recon_np = test_recon.cpu().numpy()[0][0]

                        phase_data_range = float(args.phase_normalize)
                        psnr_pha = psnr(image_true=target_np, image_test=pred_np, data_range=phase_data_range)
                        ssim_pha = ssim(
                            im1=target_np,
                            im2=pred_np,
                            data_range=phase_data_range,
                            gaussian_weights=True,
                            sigma=1.5,
                            use_sample_covariance=False,
                        )
                        rmse_pha = rmse(pred_np, target_np)
                        pcc_pha = calculate_pcc(pred_np, target_np)
                        phys_rmse = rmse(recon_np, measured_np)

                        sum_psnr_pha += psnr_pha
                        sum_ssim_pha += ssim_pha
                        sum_rmse_pha += rmse_pha
                        sum_pcc_pha += pcc_pha
                        sum_phys_rmse += phys_rmse

                        show_pc_hfssn_result(
                            save_path=os.path.join(p, f"test{idx + 1}.png"),
                            measured=measured_np,
                            target_phase=target_np,
                            pred_phase=pred_np,
                            physics_recon=recon_np,
                            metrics=[psnr_pha, ssim_pha, rmse_pha, pcc_pha, phys_rmse],
                        )

                n_val = len(test_dataset)
                sum_psnr_pha = round(sum_psnr_pha / n_val, 4)
                sum_ssim_pha = round(sum_ssim_pha / n_val, 4)
                sum_rmse_pha = round(sum_rmse_pha / n_val, 6)
                sum_pcc_pha = round(sum_pcc_pha / n_val, 4)
                sum_phys_rmse = round(sum_phys_rmse / n_val, 6)

                print(
                    f"***** [val: {it + 1}/{args.iterations} iter | "
                    f"{(it + 1) / args.chk_iter:.2f} epoch] ***** "
                    f"[PHA] PSNR: {sum_psnr_pha:.4f}, "
                    f"SSIM: {sum_ssim_pha:.4f}, "
                    f"RMSE: {sum_rmse_pha:.6f}, "
                    f"PCC: {sum_pcc_pha:.4f} ***** "
                    f"[PHYS] RMSE: {sum_phys_rmse:.6f} *****"
                )
