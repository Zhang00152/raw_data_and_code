# 物理一致性诊断脚本：能量守恒、热流方向、边界自洽、PDE残差
"""
Physical Consistency Analysis for Temperature Field Prediction

Performs four diagnostic checks on the model's full-field predictions:
  1. Energy conservation — ∇·(k∇T) closure over full domain and sub-regions
  2. Heat flux direction rationality — Fourier's law compliance, curl check
  3. Boundary condition self-consistency — domain edges + material interfaces
  4. PDE residual error — steady-state heat equation residual distribution

Usage:
  python net/physics_consistency.py --model_path model/best_model_标准.pth \
      --test_data_path data/mixed_data_new/val_data --device cuda \
      --num_samples 30 --output_dir results/physics_consistency
"""

import torch
import numpy as np
import os, sys, argparse, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from net.network import create_model

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy import stats as scistats

# ── Publication-quality global style ──
matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

MESH = (18, 34, 35)            # (D, H, W) — x, y, z
DX, DY, DZ = 1.0/17.0, 1.0/33.0, 1.0/34.0  # normalized grid spacing

# Channel layout after permute from (4,18,34,35) → (18,34,35,4):
#   ch0: temperature field (sparse, ÷100)
#   ch1: specific heat capacity Cp (÷1000)
#   ch2: thermal conductivity k (÷100)
#   ch3: density ρ (÷10000)
CH_TEMP = 0
CH_CP   = 1
CH_K    = 2
CH_RHO  = 3

# Scaling factors to restore physical units
SCALE_T  = 100.0      # temperature → °C
SCALE_CP = 1000.0     # Cp → J/(kg·K)
SCALE_K  = 100.0      # k → W/(m·K)
SCALE_RHO = 10000.0   # ρ → kg/m³


# ═══════════════════════════════════════════════════════════════════════
# Full-field inference
# ═══════════════════════════════════════════════════════════════════════

def infer_full_field(model, field_4ch, device, batch_size=256):
    """
    Infer temperature at all 18×34×35 = 21,420 grid points for one sample.

    Args:
        model: TTQN model
        field_4ch: (4, 18, 34, 35) numpy array — the 4-channel input field
        device: torch device
        batch_size: inference batch size

    Returns:
        T_pred: (18, 34, 35) numpy array — predicted temperatures in physical units (°C)
    """
    H, W, D = MESH
    total = H * W * D

    # Build query grid
    xs = torch.arange(H, dtype=torch.float32) / (H - 1)
    ys = torch.arange(W, dtype=torch.float32) / (W - 1)
    zs = torch.arange(D, dtype=torch.float32) / (D - 1)
    grid_x, grid_y, grid_z = torch.meshgrid(xs, ys, zs, indexing='ij')
    all_queries = torch.stack([grid_x, grid_y, grid_z], dim=-1).reshape(-1, 3).to(device)

    # Prepare field
    field_t = torch.tensor(field_4ch, dtype=torch.float32).permute(1, 2, 3, 0).to(device)
    # (18, 34, 35, 4)

    model.eval()
    preds = np.zeros(total, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            n = end - i
            batch_q = all_queries[i:end]
            batch_f = field_t.unsqueeze(0).expand(n, -1, -1, -1, -1)
            p = model(batch_f, batch_q)
            preds[i:end] = p.cpu().numpy().ravel()

    # Restore to physical °C
    T_pred = preds.reshape(H, W, D) * SCALE_T
    return T_pred


# ═══════════════════════════════════════════════════════════════════════
# 1. Energy Conservation Check
# ═══════════════════════════════════════════════════════════════════════

def compute_energy_conservation(T_pred, field_4ch, grid_spacing=None):
    """
    Check ∇·(k∇T) = 0 (steady-state energy conservation).

    For a control volume, the net heat flux through all 6 faces should be zero
    when there is no internal heat generation and the system is at steady state.

    Computes:
      - Full-domain RMS of ∇·(k∇T)
      - Net flux imbalance (integral of divergence over domain)
      - Regional breakdown (interior vs boundary layers)

    Args:
        T_pred: (18, 34, 35) predicted temperature field in °C
        field_4ch: (4, 18, 34, 35) raw input field (scaled units)

    Returns:
        dict with keys: rms_residual, net_flux_imbalance, interior_rms,
                        boundary_rms, divergence_field
    """
    H, W, D = MESH
    k_field = field_4ch[CH_K] * SCALE_K  # restore to W/(m·K)

    # Finite-difference flux divergence on full grid
    # At each interior point (i,j,k):
    #   ∇·(k∇T) ≈ ∂/∂x(k·∂T/∂x) + ∂/∂y(k·∂T/∂y) + ∂/∂z(k·∂T/∂z)
    #
    # Half-grid k using harmonic mean
    eps = 1e-8

    # ── X-direction ──
    # k at half-grid: k_{i+1/2} = 2/(1/k_i + 1/k_{i+1})
    k_half_xp = 2.0 / (1.0/(k_field[:-1, :, :] + eps) + 1.0/(k_field[1:, :, :] + eps))
    k_half_xn = 2.0 / (1.0/(k_field[1:, :, :] + eps) + 1.0/(k_field[:-1, :, :] + eps))
    # Flux: q_x = -k · ∂T/∂x
    flux_xp = -k_half_xp * (T_pred[1:, :, :] - T_pred[:-1, :, :])  # / DX (normalized)
    # Divergence contribution: (flux_{i+1/2} - flux_{i-1/2}) / DX
    # Interior points only (1:-1)
    div_x = np.zeros_like(T_pred)
    div_x[1:-1, :, :] = (flux_xp[1:, :, :] - flux_xp[:-1, :, :]) / DX

    # ── Y-direction ──
    k_half_yp = 2.0 / (1.0/(k_field[:, :-1, :] + eps) + 1.0/(k_field[:, 1:, :] + eps))
    flux_yp = -k_half_yp * (T_pred[:, 1:, :] - T_pred[:, :-1, :])
    div_y = np.zeros_like(T_pred)
    div_y[:, 1:-1, :] = (flux_yp[:, 1:, :] - flux_yp[:, :-1, :]) / DY

    # ── Z-direction ──
    k_half_zp = 2.0 / (1.0/(k_field[:, :, :-1] + eps) + 1.0/(k_field[:, :, 1:] + eps))
    flux_zp = -k_half_zp * (T_pred[:, :, 1:] - T_pred[:, :, :-1])
    div_z = np.zeros_like(T_pred)
    div_z[:, :, 1:-1] = (flux_zp[:, :, 1:] - flux_zp[:, :, :-1]) / DZ

    divergence = div_x + div_y + div_z  # (18, 34, 35)

    # Valid interior region (exclude outermost boundary layer where FD is incomplete)
    interior = divergence[1:-1, 1:-1, 1:-1]
    boundary = np.concatenate([
        divergence[0, :, :].ravel(), divergence[-1, :, :].ravel(),
        divergence[:, 0, :].ravel(), divergence[:, -1, :].ravel(),
        divergence[:, :, 0].ravel(), divergence[:, :, -1].ravel(),
    ])

    rms_total = np.sqrt(np.mean(divergence ** 2))
    rms_interior = np.sqrt(np.mean(interior ** 2))
    rms_boundary = np.sqrt(np.mean(boundary ** 2))
    net_flux = np.sum(divergence)  # should approach 0 for conservative field

    return {
        'rms_residual': rms_total,
        'rms_interior': rms_interior,
        'rms_boundary': rms_boundary,
        'net_flux_imbalance': net_flux,
        'divergence_field': divergence,
    }


# ═══════════════════════════════════════════════════════════════════════
# 2. Heat Flux Direction Rationality
# ═══════════════════════════════════════════════════════════════════════

def compute_flux_direction_check(T_pred, field_4ch):
    """
    Verify Fourier's law: q = -k∇T, where heat flows from hot to cold.

    Checks:
      1. q · ∇T ≤ 0 for all points (mathematically guaranteed if k>0, but
         numerical gradient noise can cause local violations)
      2. Curl of q — should be zero for uniform k (irrotational)
      3. Flux magnitude distribution relative to temperature gradient

    Args:
        T_pred: (18, 34, 35) predicted temperature field in °C
        field_4ch: (4, 18, 34, 35) raw input field

    Returns:
        dict with keys: violation_rate, curl_rms, flux_gradient_correlation, ...
    """
    k_field = field_4ch[CH_K] * SCALE_K

    # Compute gradients via central differences (interior only)
    grad_x = np.zeros_like(T_pred)
    grad_y = np.zeros_like(T_pred)
    grad_z = np.zeros_like(T_pred)

    grad_x[1:-1, :, :] = (T_pred[2:, :, :] - T_pred[:-2, :, :]) / (2 * DX)
    grad_y[:, 1:-1, :] = (T_pred[:, 2:, :] - T_pred[:, :-2, :]) / (2 * DY)
    grad_z[:, :, 1:-1] = (T_pred[:, :, 2:] - T_pred[:, :, :-2]) / (2 * DZ)

    # Heat flux vector field
    qx = -k_field * grad_x
    qy = -k_field * grad_y
    qz = -k_field * grad_z

    # Check 1: q · ∇T (dot product)
    # Fourier's law: q = -k∇T, so q·∇T = -k|∇T|² ≤ 0 always
    q_dot_gradT = qx * grad_x + qy * grad_y + qz * grad_z
    interior_mask = np.zeros_like(T_pred, dtype=bool)
    interior_mask[1:-1, 1:-1, 1:-1] = True
    interior_dots = q_dot_gradT[interior_mask]
    # Violations: dot product > 0 (numerical artifacts)
    violation_rate = np.mean(interior_dots > 0)

    # Check 2: Curl of q (for uniform k: ∇×q = -∇×(k∇T) = -∇k×∇T - k∇×∇T)
    # ∇×∇T = 0 always, so curl comes from ∇k×∇T (material heterogeneity)
    curl_x = np.zeros_like(T_pred)
    curl_y = np.zeros_like(T_pred)
    curl_z = np.zeros_like(T_pred)

    # curl_x = d(qz)/dy - d(qy)/dz — valid for all x, interior y,z
    curl_x[:, 1:-1, 1:-1] = (
        (qz[:, 2:, 1:-1] - qz[:, :-2, 1:-1]) / (2 * DY) -
        (qy[:, 1:-1, 2:] - qy[:, 1:-1, :-2]) / (2 * DZ)
    )
    # curl_y = d(qx)/dz - d(qz)/dx — valid for interior x,z, interior y
    curl_y[1:-1, 1:-1, 1:-1] = (
        (qx[1:-1, 1:-1, 2:] - qx[1:-1, 1:-1, :-2]) / (2 * DZ) -
        (qz[2:, 1:-1, 1:-1] - qz[:-2, 1:-1, 1:-1]) / (2 * DX)
    )
    # curl_z = d(qy)/dx - d(qx)/dy — valid for interior x,y, interior z
    curl_z[1:-1, 1:-1, 1:-1] = (
        (qy[2:, 1:-1, 1:-1] - qy[:-2, 1:-1, 1:-1]) / (2 * DX) -
        (qx[1:-1, 2:, 1:-1] - qx[1:-1, :-2, 1:-1]) / (2 * DY)
    )

    curl_mag = np.sqrt(curl_x**2 + curl_y**2 + curl_z**2)
    curl_rms = np.sqrt(np.mean(curl_mag[1:-1, 1:-1, 1:-1] ** 2))

    # Check 3: Correlation between |∇T| and |q| — should be near-perfect if k varies slowly
    grad_mag = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    q_mag = np.sqrt(qx**2 + qy**2 + qz**2)
    valid = (grad_mag > 0) & interior_mask
    if valid.sum() > 10:
        corr, _ = scistats.pearsonr(q_mag[valid].ravel(), grad_mag[valid].ravel())
    else:
        corr = np.nan

    return {
        'violation_rate': violation_rate,
        'curl_rms': curl_rms,
        'flux_gradient_correlation': corr,
        'gradient_field': (grad_x, grad_y, grad_z),
        'flux_field': (qx, qy, qz),
        'curl_field': (curl_x, curl_y, curl_z),
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. Boundary Condition Self-Consistency
# ═══════════════════════════════════════════════════════════════════════

def compute_boundary_consistency(T_input, T_pred, field_4ch):
    """
    Check self-consistency at boundaries.

    (a) Domain edges: compare predicted vs input temperature at the 6 boundary faces.
        The input field provides the ambient thermal context — consistency here means
        the prediction respects the input spatial structure.

    (b) Material interfaces: where k or ρ changes sharply (organ-tissue boundaries),
        physical constraints require:
          - Temperature continuity: T_organ = T_tissue at the interface
          - Heat flux continuity: k_organ · ∂T_organ/∂n = k_tissue · ∂T_tissue/∂n

    Args:
        T_input: (18, 34, 35) input temperature field (channel 0, scaled → °C)
        T_pred: (18, 34, 35) predicted temperature field in °C
        field_4ch: (4, 18, 34, 35) raw input field

    Returns:
        dict with boundary consistency metrics
    """
    H, W, D = MESH
    k_field = field_4ch[CH_K] * SCALE_K

    # ── (a) Domain boundary consistency ──
    boundary_masks = {
        'face_x0':  (0,   slice(None), slice(None)),
        'face_x1':  (-1,  slice(None), slice(None)),
        'face_y0':  (slice(None), 0,   slice(None)),
        'face_y1':  (slice(None), -1,  slice(None)),
        'face_z0':  (slice(None), slice(None), 0),
        'face_z1':  (slice(None), slice(None), -1),
    }

    face_errors = {}
    for name, idx in boundary_masks.items():
        t_in = T_input[idx].ravel()
        t_pr = T_pred[idx].ravel()
        valid = ~np.isnan(t_in) & ~np.isnan(t_pr)
        if valid.sum() > 0:
            face_errors[name] = np.sqrt(np.mean((t_in[valid] - t_pr[valid]) ** 2))

    # ── (b) Material interface consistency ──
    # Detect interfaces: where k gradient magnitude exceeds threshold
    grad_kx = np.zeros_like(k_field)
    grad_ky = np.zeros_like(k_field)
    grad_kz = np.zeros_like(k_field)
    grad_kx[1:-1, :, :] = np.abs(k_field[2:, :, :] - k_field[:-2, :, :]) / (2 * DX)
    grad_ky[:, 1:-1, :] = np.abs(k_field[:, 2:, :] - k_field[:, :-2, :]) / (2 * DY)
    grad_kz[:, :, 1:-1] = np.abs(k_field[:, :, 2:] - k_field[:, :, :-2]) / (2 * DZ)
    grad_k_mag = np.sqrt(grad_kx**2 + grad_ky**2 + grad_kz**2)

    # Interface mask: top 10% of k-gradient magnitude
    thresh = np.percentile(grad_k_mag[1:-1, 1:-1, 1:-1], 90)
    interface_mask = (grad_k_mag >= thresh) & ~np.isnan(T_pred)
    # Interior subset of interfaces (for valid FD)
    interior = np.zeros_like(T_pred, dtype=bool)
    interior[1:-1, 1:-1, 1:-1] = True
    interface_mask = interface_mask & interior

    # Temperature jump across interfaces
    # Estimate: for each interface point, compute |T_center - mean(T_neighbors)|
    if interface_mask.sum() > 10:
        T_jumps = []
        flux_jumps = []
        idxs = np.argwhere(interface_mask)
        np.random.shuffle(idxs)
        for i, j, k_sample in idxs[:2000]:  # sample up to 2000 interface points
            neighbors = []
            for di, dj, dk in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                ni, nj, nk = i+di, j+dj, k_sample+dk
                if 0 <= ni < H and 0 <= nj < W and 0 <= nk < D:
                    neighbors.append(T_pred[ni, nj, nk])
            if neighbors:
                T_jumps.append(abs(T_pred[i, j, k_sample] - np.mean(neighbors)))

            # Normal flux continuity: skip for brevity (requires face-normal identification)

        t_jump_mean = np.mean(T_jumps) if T_jumps else 0.0
        t_jump_max = np.max(T_jumps) if T_jumps else 0.0
    else:
        t_jump_mean = t_jump_max = 0.0

    # ── (c) Adiabatic boundary check (if applicable) ──
    # Check if outer faces approximate ∂T/∂n ≈ 0
    normal_gradients = {}
    grad_x = np.zeros_like(T_pred)
    grad_y = np.zeros_like(T_pred)
    grad_z = np.zeros_like(T_pred)
    grad_x[1:-1, :, :] = (T_pred[2:, :, :] - T_pred[:-2, :, :]) / (2 * DX)
    grad_y[:, 1:-1, :] = (T_pred[:, 2:, :] - T_pred[:, :-2, :]) / (2 * DY)
    grad_z[:, :, 1:-1] = (T_pred[:, :, 2:] - T_pred[:, :, :-2]) / (2 * DZ)

    for name, (idx, normal) in [
        ('x0', (0, 'x')), ('x1', (-1, 'x')),
        ('y0', (0, 'y')), ('y1', (-1, 'y')),
        ('z0', (0, 'z')), ('z1', (-1, 'z')),
    ]:
        if normal == 'x':
            ng = np.abs(grad_x[idx, :, :]).mean()
        elif normal == 'y':
            ng = np.abs(grad_y[:, idx, :]).mean()
        else:
            ng = np.abs(grad_z[:, :, idx]).mean()
        normal_gradients[name] = float(ng)

    return {
        'face_boundary_rmse': face_errors,
        'mean_face_rmse': np.mean(list(face_errors.values())),
        'interface_temperature_jump_mean': t_jump_mean,
        'interface_temperature_jump_max': t_jump_max,
        'normal_gradients': normal_gradients,
        'interface_mask_fraction': interface_mask.mean(),
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. PDE Residual Error
# ═══════════════════════════════════════════════════════════════════════

def compute_pde_residual_full(T_pred, field_4ch):
    """
    Compute the steady-state heat equation residual on the full grid:
        R = ∇·(k∇T)

    Uses harmonic-mean k at half-grid interfaces (same formulation as
    train_pde_ablation.py but applied to the entire 3D grid at once).

    Also computes the same residual on the INPUT temperature field for comparison,
    showing whether the model prediction is more physically consistent than
    the raw input.

    Args:
        T_pred: (18, 34, 35) predicted temperature field in °C
        field_4ch: (4, 18, 34, 35) raw input field (scaled units)

    Returns:
        dict with RMS, max, spatial distribution, and input-field baseline
    """
    H, W, D = MESH
    k_field = field_4ch[CH_K] * SCALE_K
    T_input = field_4ch[CH_TEMP] * SCALE_T

    eps = 1e-8

    def _compute_divergence(T):
        """Compute ∇·(k∇T) on the full grid."""
        # X-direction
        k_half_xp = 2.0 / (1.0/(k_field[:-1, :, :] + eps) + 1.0/(k_field[1:, :, :] + eps))
        flux_x = -k_half_xp * (T[1:, :, :] - T[:-1, :, :])
        div_x = np.zeros_like(T)
        div_x[1:-1, :, :] = (flux_x[1:, :, :] - flux_x[:-1, :, :]) / DX

        # Y-direction
        k_half_yp = 2.0 / (1.0/(k_field[:, :-1, :] + eps) + 1.0/(k_field[:, 1:, :] + eps))
        flux_y = -k_half_yp * (T[:, 1:, :] - T[:, :-1, :])
        div_y = np.zeros_like(T)
        div_y[:, 1:-1, :] = (flux_y[:, 1:, :] - flux_y[:, :-1, :]) / DY

        # Z-direction
        k_half_zp = 2.0 / (1.0/(k_field[:, :, :-1] + eps) + 1.0/(k_field[:, :, 1:] + eps))
        flux_z = -k_half_zp * (T[:, :, 1:] - T[:, :, :-1])
        div_z = np.zeros_like(T)
        div_z[:, :, 1:-1] = (flux_z[:, :, 1:] - flux_z[:, :, :-1]) / DZ

        return div_x + div_y + div_z

    R_pred = _compute_divergence(T_pred)
    R_input = _compute_divergence(T_input)

    # Interior region (exclude boundary layer where FD is incomplete)
    interior = np.s_[1:-1, 1:-1, 1:-1]

    R_pred_int = R_pred[interior]
    R_input_int = R_input[interior]

    # Statistics
    rms_pred = float(np.sqrt(np.mean(R_pred_int ** 2)))
    rms_input = float(np.sqrt(np.mean(R_input_int ** 2)))
    max_pred = float(np.max(np.abs(R_pred_int)))
    max_input = float(np.max(np.abs(R_input_int)))

    # Relative improvement: how much more physically consistent is the prediction?
    rel_improve = (rms_input - rms_pred) / (rms_input + eps) * 100  # positive = better

    # Spatial distribution statistics
    p50_pred = float(np.percentile(np.abs(R_pred_int), 50))
    p95_pred = float(np.percentile(np.abs(R_pred_int), 95))
    p99_pred = float(np.percentile(np.abs(R_pred_int), 99))

    return {
        'rms_pred': rms_pred,
        'rms_input': rms_input,
        'max_pred': max_pred,
        'max_input': max_input,
        'relative_improvement_pct': rel_improve,
        'p50_abs_residual': p50_pred,
        'p95_abs_residual': p95_pred,
        'p99_abs_residual': p99_pred,
        'residual_field_pred': R_pred,
        'residual_field_input': R_input,
    }


# ═══════════════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════════════

def plot_physics_diagnostics(all_results, T_pred_samples, field_samples, output_dir):
    """
    Generate publication-quality figures summarizing the four analyses.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Figure 1: PDE residual comparison (predicted vs input) ──
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    rms_preds = [r['pde']['rms_pred'] for r in all_results]
    rms_inputs = [r['pde']['rms_input'] for r in all_results]

    # 1a: Histogram of PDE residuals (predicted vs input)
    ax = axes[0, 0]
    ax.hist(rms_inputs, bins=25, alpha=0.6, label=f'Input field\n(mean={np.mean(rms_inputs):.1f})',
            color='#2166AC', edgecolor='white', linewidth=0.3)
    ax.hist(rms_preds, bins=25, alpha=0.7, label=f'Predicted field\n(mean={np.mean(rms_preds):.1f})',
            color='#B2182B', edgecolor='white', linewidth=0.3)
    ax.set_xlabel(r'RMS of $\nabla\cdot(k\nabla T)$ (W/m³)')
    ax.set_ylabel('Count')
    ax.legend(fontsize=8)
    ax.set_title('PDE Residual Distribution')

    # 1b: Scatter: input RMS vs predicted RMS per sample
    ax = axes[0, 1]
    ax.scatter(rms_inputs, rms_preds, c='#333333', s=18, alpha=0.7, edgecolors='none')
    lo = min(min(rms_inputs), min(rms_preds))
    hi = max(max(rms_inputs), max(rms_preds))
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1.0, alpha=0.6)
    ax.set_xlabel('Input PDE residual RMS (W/m³)')
    ax.set_ylabel('Predicted PDE residual RMS (W/m³)')
    ax.set_title('Per-Sample Residual Comparison')

    # 1c: Relative improvement bar
    ax = axes[0, 2]
    improvements = [r['pde']['relative_improvement_pct'] for r in all_results]
    colors_imp = ['#2166AC' if v > 0 else '#B2182B' for v in improvements]
    ax.bar(range(len(improvements)), sorted(improvements, reverse=True),
           color=colors_imp if len(improvements) <= 30 else '#555555', alpha=0.8, width=0.8)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Sample (sorted)')
    ax.set_ylabel('Relative improvement (%)')
    ax.set_title('PDE Consistency Improvement\n(positive = prediction better)')

    # 1d: Energy conservation - flux imbalance
    ax = axes[1, 0]
    net_fluxes = [abs(r['energy']['net_flux_imbalance']) for r in all_results]
    ax.hist(net_fluxes, bins=25, color='#4DAF4A', alpha=0.8, edgecolor='white', linewidth=0.3)
    ax.set_xlabel('|Net flux imbalance| (W/m³ · voxels)')
    ax.set_ylabel('Count')
    ax.set_title('Energy Conservation:\nNet Flux Imbalance')

    # 1e: Heat flux direction violations
    ax = axes[1, 1]
    violations = [r['flux']['violation_rate'] * 100 for r in all_results]
    ax.hist(violations, bins=25, color='#FF7F00', alpha=0.8, edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='black', lw=1.0)
    ax.set_xlabel('q·∇T > 0 violation rate (%)')
    ax.set_ylabel('Count')
    ax.set_title('Fourier Direction Compliance\n(ideal = 0%)')

    # 1f: Interface temperature jumps
    ax = axes[1, 2]
    jumps = [r['boundary']['interface_temperature_jump_mean'] for r in all_results]
    ax.hist(jumps, bins=25, color='#984EA3', alpha=0.8, edgecolor='white', linewidth=0.3)
    ax.set_xlabel('Mean |T - T_neighbor| at interfaces (°C)')
    ax.set_ylabel('Count')
    ax.set_title('Material Interface\nTemperature Continuity')

    fig.suptitle('Physical Consistency Diagnostics', fontsize=15, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig_physics_diagnostics.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {output_dir}/fig_physics_diagnostics.png")

    # ── Figure 2: Spatial residual maps for the median-error sample ──
    median_idx = np.argsort([r['pde']['rms_pred'] for r in all_results])[len(all_results)//2]
    T_med = T_pred_samples[median_idx]
    field_med = field_samples[median_idx]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    z_planes = [6, 17, 28]
    R_pred = all_results[median_idx]['pde']['residual_field_pred']
    R_input = all_results[median_idx]['pde']['residual_field_input']

    vmax_pred = np.percentile(np.abs(R_pred), 98)
    vmax_input = np.percentile(np.abs(R_input), 98)
    vmax_shared = max(vmax_pred, vmax_input)

    for col, zp in enumerate(z_planes):
        # Top: predicted field residual
        ax = axes[0, col]
        im = ax.imshow(R_pred[:, :, zp].T, origin='lower', cmap='RdBu_r',
                        vmin=-vmax_shared, vmax=vmax_shared, aspect='auto')
        ax.set_title(f'Predicted, $z={zp}$', fontsize=11)
        ax.set_xlabel('$X$')
        if col == 0: ax.set_ylabel('$Y$')

        # Bottom: input field residual
        ax = axes[1, col]
        ax.imshow(R_input[:, :, zp].T, origin='lower', cmap='RdBu_r',
                   vmin=-vmax_shared, vmax=vmax_shared, aspect='auto')
        ax.set_title(f'Input field, $z={zp}$', fontsize=11)
        ax.set_xlabel('$X$')
        if col == 0: ax.set_ylabel('$Y$')

    cax = fig.add_axes([0.92, 0.15, 0.012, 0.70])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$\nabla \cdot (k\nabla T)$  (norm. units)', fontsize=10)

    fig.suptitle(f'PDE Residual Spatial Distribution (sample #{median_idx})',
                 fontsize=13, fontweight='bold')
    plt.subplots_adjust(left=0.05, right=0.90, top=0.92, bottom=0.06)
    fig.savefig(os.path.join(output_dir, 'fig_pde_residual_maps.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {output_dir}/fig_pde_residual_maps.png")

    # ── Figure 3: Flux vector field on a representative 2D slice ──
    zp_center = 17  # middle Z-plane
    T_slice = T_med[:, :, zp_center]
    k_slice = field_med[CH_K] * SCALE_K
    k_slice_2d = k_slice[:, :, zp_center]

    grad_x_s = np.zeros_like(T_slice)
    grad_y_s = np.zeros_like(T_slice)
    grad_x_s[1:-1, :] = (T_slice[2:, :] - T_slice[:-2, :]) / (2 * DX)
    grad_y_s[:, 1:-1] = (T_slice[:, 2:] - T_slice[:, :-2]) / (2 * DY)

    qx_s = -k_slice_2d * grad_x_s
    qy_s = -k_slice_2d * grad_y_s

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(T_slice.T, origin='lower', cmap='coolwarm', aspect='auto',
                    extent=[0, MESH[0]-1, 0, MESH[1]-1])

    # Subsample for quiver
    step = 2
    X, Y = np.meshgrid(np.arange(0, MESH[0], step), np.arange(0, MESH[1], step),
                        indexing='ij')
    QX = qx_s[::step, ::step]
    QY = qy_s[::step, ::step]
    Qmag = np.sqrt(QX**2 + QY**2)
    if Qmag.max() > 0:
        QX_n = QX / (Qmag.max() + 1e-8)
        QY_n = QY / (Qmag.max() + 1e-8)

    ax.quiver(X, Y, QX, QY, alpha=0.5, color='black',
              width=0.003, scale=Qmag.max() * 3 if Qmag.max() > 0 else 1)

    cb = plt.colorbar(im, ax=ax)
    cb.set_label('Temperature (°C)', fontsize=10)
    ax.set_xlabel('$X$')
    ax.set_ylabel('$Y$')
    ax.set_title(f'Heat Flux Direction (z={zp_center})\nArrows: $q = -k\\nabla T$',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'fig_flux_direction.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  [saved] {output_dir}/fig_flux_direction.png")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Physical Consistency Analysis for Temperature Field Prediction')
    parser.add_argument('--model_path', type=str,
                        default='model/best_model_标准.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--test_data_path', type=str,
                        default='data/mixed_data_new/val_data',
                        help='Path to test data directory')
    parser.add_argument('--num_samples', type=int, default=30,
                        help='Number of test samples to analyze (full-field inference per sample)')
    parser.add_argument('--output_dir', type=str,
                        default='results/physics_consistency',
                        help='Output directory for results and figures')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: cuda or cpu')
    args = parser.parse_args()

    # Resolve paths relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_root, args.model_path) if not os.path.isabs(args.model_path) else args.model_path
    data_path = os.path.join(project_root, args.test_data_path) if not os.path.isabs(args.test_data_path) else args.test_data_path
    output_dir = os.path.join(project_root, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("=" * 72)
    print("  Physical Consistency Analysis")
    print("=" * 72)
    print(f"  Model: {model_path}")
    print(f"  Data:  {data_path}")
    print(f"  Device: {device}")
    print(f"  Samples: {args.num_samples}")
    print()

    # ── Load model ──
    print("[1/5] Loading model...", flush=True)
    model = create_model().to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()
    print("  Model loaded.")

    # ── Load test data ──
    print("[2/5] Loading test data...", flush=True)
    test_data = np.load(os.path.join(data_path, 'labeled_data.npy')).astype(np.float32)
    test_labels = np.load(os.path.join(data_path, 'labels.npy')).astype(np.float32)
    test_coords = np.load(os.path.join(data_path, 'coordinates.npy')).astype(np.float32)

    total_samples = len(test_data)
    n_samples = min(args.num_samples, total_samples)
    # Stratified sampling: cover the full temperature range
    label_bins = np.linspace(test_labels.min(), test_labels.max(), n_samples + 1)
    sample_indices = []
    for i in range(n_samples):
        mask = (test_labels[:, 0] >= label_bins[i]) & (test_labels[:, 0] < label_bins[i+1])
        idxs = np.where(mask)[0]
        if len(idxs) > 0:
            sample_indices.append(int(np.random.choice(idxs)))
    # Fill remaining with random
    while len(sample_indices) < n_samples:
        cand = np.random.randint(0, total_samples)
        if cand not in sample_indices:
            sample_indices.append(int(cand))
    sample_indices = np.array(sample_indices[:n_samples])
    print(f"  Loaded {total_samples} total, analyzing {len(sample_indices)} samples.")
    print(f"  Label range: {test_labels.min():.4f} ~ {test_labels.max():.4f}")

    # ── Full-field inference ──
    print("[3/5] Running full-field inference...", flush=True)
    T_pred_samples = []
    field_samples_4ch = []
    T_input_samples = []

    t0 = time.time()
    for i, idx in enumerate(sample_indices):
        field_4ch = test_data[idx]  # (4, 18, 34, 35)
        T_pred = infer_full_field(model, field_4ch, device)
        T_pred_samples.append(T_pred)
        field_samples_4ch.append(field_4ch)
        T_input_samples.append(field_4ch[CH_TEMP] * SCALE_T)

        if (i + 1) % max(1, n_samples // 5) == 0:
            print(f"    {i+1}/{n_samples} samples done "
                  f"({(time.time()-t0)/(i+1):.1f}s per sample)", flush=True)

    elapsed = time.time() - t0
    print(f"  Full-field inference complete: {elapsed:.0f}s ({elapsed/n_samples:.1f}s/sample)")

    # ── Physics analysis ──
    print("[4/5] Running physics consistency checks...", flush=True)
    all_results = []

    for i in range(n_samples):
        T_pred = T_pred_samples[i]
        field_4ch = field_samples_4ch[i]

        result = {}

        # 1. Energy conservation
        result['energy'] = compute_energy_conservation(T_pred, field_4ch)

        # 2. Heat flux direction
        result['flux'] = compute_flux_direction_check(T_pred, field_4ch)

        # 3. Boundary consistency
        T_input = field_4ch[CH_TEMP] * SCALE_T
        result['boundary'] = compute_boundary_consistency(T_input, T_pred, field_4ch)

        # 4. PDE residual
        result['pde'] = compute_pde_residual_full(T_pred, field_4ch)

        all_results.append(result)

        if (i + 1) % max(1, n_samples // 5) == 0:
            # Quick progress metric
            rms_pde = result['pde']['rms_pred']
            viol = result['flux']['violation_rate'] * 100
            print(f"    [{i+1}/{n_samples}] PDE RMS={rms_pde:.2f}, "
                  f"Fourier violations={viol:.2f}%", flush=True)

    # ── Aggregate and report ──
    print("\n[5/5] Aggregating results...\n")
    pde_rms_vals  = [r['pde']['rms_pred'] for r in all_results]
    pde_imp_vals  = [r['pde']['relative_improvement_pct'] for r in all_results]
    viol_vals     = [r['flux']['violation_rate'] * 100 for r in all_results]
    curl_vals     = [r['flux']['curl_rms'] for r in all_results]
    e_rms_vals    = [r['energy']['rms_residual'] for r in all_results]
    jump_vals     = [r['boundary']['interface_temperature_jump_mean'] for r in all_results]
    face_vals     = [r['boundary']['mean_face_rmse'] for r in all_results]

    # ── Report ──
    print("=" * 72)
    print("  PHYSICAL CONSISTENCY REPORT")
    print("=" * 72)
    print()
    print(f"  Samples analyzed: {n_samples}")
    print(f"  Grid: {MESH[0]}×{MESH[1]}×{MESH[2]} = {MESH[0]*MESH[1]*MESH[2]:,} points")
    print()

    print("  ── 1. Energy Conservation (∇·(k∇T) = 0) ──")
    print(f"    Full-domain RMS residual:       {np.mean(e_rms_vals):.2f} ± {np.std(e_rms_vals):.2f} W/m³")
    e_int_vals = [r['energy']['rms_interior'] for r in all_results]
    e_bnd_vals = [r['energy']['rms_boundary'] for r in all_results]
    print(f"    Interior RMS:                   {np.mean(e_int_vals):.2f} ± {np.std(e_int_vals):.2f} W/m³")
    print(f"    Boundary RMS:                   {np.mean(e_bnd_vals):.2f} ± {np.std(e_bnd_vals):.2f} W/m³")
    print()

    print("  ── 2. Heat Flux Direction Rationality ──")
    print(f"    Fourier violation rate (q·∇T>0): {np.mean(viol_vals):.2f} ± {np.std(viol_vals):.2f} %")
    print(f"    Curl of q (RMS):                {np.mean(curl_vals):.4f} ± {np.std(curl_vals):.4f}")
    corr_vals = [r['flux']['flux_gradient_correlation'] for r in all_results]
    corr_valid = [v for v in corr_vals if not np.isnan(v)]
    print(f"    |q| vs |∇T| correlation:        {np.mean(corr_valid):.4f} (ideal = 1.0)")
    print()

    print("  ── 3. Boundary Condition Self-Consistency ──")
    print(f"    Mean face boundary RMSE:        {np.mean(face_vals):.2f} ± {np.std(face_vals):.2f} °C")
    print(f"    Interface T-jump (mean):        {np.mean(jump_vals):.3f} ± {np.std(jump_vals):.3f} °C")
    # Per-face breakdown
    face_names = ['face_x0', 'face_x1', 'face_y0', 'face_y1', 'face_z0', 'face_z1']
    for fn in face_names:
        vals = [r['boundary']['face_boundary_rmse'].get(fn, 0) for r in all_results]
        print(f"      {fn}: {np.mean(vals):.2f} ± {np.std(vals):.2f} °C")
    print()

    print("  ── 4. PDE Residual Error ──")
    print(f"    Predicted field RMS:            {np.mean(pde_rms_vals):.2f} ± {np.std(pde_rms_vals):.2f} W/m³")
    pde_input_vals = [r['pde']['rms_input'] for r in all_results]
    print(f"    Input field RMS:                {np.mean(pde_input_vals):.2f} ± {np.std(pde_input_vals):.2f} W/m³")
    print(f"    Relative improvement:           {np.mean(pde_imp_vals):.1f} ± {np.std(pde_imp_vals):.1f} %")
    print(f"      (positive = model prediction is MORE physically consistent than input)")
    pde_max_vals = [r['pde']['max_pred'] for r in all_results]
    print(f"    Max |residual|:                 {np.mean(pde_max_vals):.1f} ± {np.std(pde_max_vals):.1f} W/m³")
    print()

    print("  ── Summary Verdict ──")
    if np.mean(pde_imp_vals) > 5:
        print("  ✓ Model predictions are significantly more physically consistent")
        print("    than the input temperature field, suggesting learned physical")
        print("    regularization despite pure data-driven training.")
    elif np.mean(pde_imp_vals) > -5:
        print("  ≈ Model predictions have comparable physical consistency to")
        print("    the input field. The model preserves the physical structure")
        print("    of the data without introducing artificial violations.")
    else:
        print("  ⚠ Model predictions introduce additional PDE violations beyond")
        print("    the input field — consider adding weak physics regularization.")
    print("=" * 72)

    # ── Generate figures ──
    print("\nGenerating figures...")
    plot_physics_diagnostics(all_results, T_pred_samples, field_samples_4ch, output_dir)

    # ── Save numerical results ──
    results_dict = {
        'num_samples': n_samples,
        'mesh': MESH,
        'pde_rms_pred': pde_rms_vals,
        'pde_rms_input': pde_input_vals,
        'pde_improvement_pct': pde_imp_vals,
        'energy_rms': e_rms_vals,
        'energy_rms_interior': e_int_vals,
        'energy_rms_boundary': e_bnd_vals,
        'fourier_violation_pct': viol_vals,
        'curl_rms': curl_vals,
        'flux_grad_correlation': corr_vals,
        'interface_T_jump': jump_vals,
        'face_boundary_rmse_mean': face_vals,
    }
    np.savez(os.path.join(output_dir, 'physics_consistency_results.npz'), **results_dict)
    print(f"\nNumerical results saved to: {output_dir}/physics_consistency_results.npz")
    print("Done.")


if __name__ == '__main__':
    main()
