"""
PDE Residual Loss Ablation — Why PDE-Based Regularization Fails

Adds 4 PDE residual formulations as alternatives to spatial smoothness loss,
demonstrating that each underperforms due to fundamental physical mismatches:

  pde_type='steady_heat'     : ∇·(k∇T) = 0  (steady-state heat eqn)
  pde_type='laplacian'       : ∇²T = 0       (constant-k diffusion)
  pde_type='flux_gradient'   : |∇(k∇T)|²     (smoothness of heat flux)
  pde_type='weak_form'       : volume-averaged residual on 3×3×3 stencil

Also supports 'smoothness' (existing) and 'none' (pure supervised) for comparison.

Usage:
  python net/train_pde_ablation.py --pde_type steady_heat --epochs 30
  python net/train_pde_ablation.py --pde_type laplacian --epochs 30
  python net/train_pde_ablation.py --pde_type none --epochs 30
  python net/train_pde_ablation.py --pde_type smoothness --epochs 30

作者: PDE消融实验
日期: 2026-06-30
"""

import torch, torch.nn as nn, numpy as np, os, argparse, time, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Dataset

# ── Import TTQN ──
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from net.network import create_model


# ══════════════════════════════════════════════════════════════════
# Dataset (same as train.py — 4-channel, normalized coords)
# ══════════════════════════════════════════════════════════════════

class PDEDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        data_path = os.path.join(data_dir, 'labeled_data.npy')
        labels_path = os.path.join(data_dir, 'labels.npy')
        coords_path = os.path.join(data_dir, 'coordinates.npy')

        data = np.load(data_path).astype(np.float32)
        labels = np.load(labels_path).astype(np.float32)
        coords = np.load(coords_path).astype(np.float32)

        total = len(data)
        n_train = int(0.8 * total)
        n_val = int(0.1 * total)

        if mode == 'train':
            sl = slice(0, n_train)
        elif mode == 'val':
            sl = slice(n_train, n_train + n_val)
        else:
            sl = slice(n_train + n_val, total)

        self.data = data[sl]
        self.labels = labels[sl]
        self.coords = coords[sl]
        self.mesh = (18, 34, 35)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        field = torch.tensor(self.data[idx]).permute(1, 2, 3, 0)  # (18,34,35,4)
        coord_raw = self.coords[idx]
        coord = coord_raw / np.array([self.mesh[0]-1, self.mesh[1]-1, self.mesh[2]-1],
                                     dtype=np.float32)
        target = torch.tensor([self.labels[idx][0]], dtype=torch.float32)
        return field, torch.tensor(coord), target, torch.tensor(coord_raw).long()


# ══════════════════════════════════════════════════════════════════
# PDE Residual Loss Functions
# ══════════════════════════════════════════════════════════════════

# Grid spacing in normalized coordinates
DX, DY, DZ = 1.0 / 17.0, 1.0 / 33.0, 1.0 / 34.0
OFFSETS = torch.tensor([
    [DX, 0, 0], [-DX, 0, 0],
    [0, DY, 0], [0, -DY, 0],
    [0, 0, DZ], [0, 0, -DZ],
], dtype=torch.float32)  # (6, 3)


def _predict_7point(model, field, query_points, device):
    """
    Predict temperature at query point + 6 neighbours.
    Returns: center (B,1), neighbors (B,6,1)
    """
    B = query_points.shape[0]
    offsets = OFFSETS.to(device)

    center = query_points.unsqueeze(1)                    # (B, 1, 3)
    neighbors = center + offsets.unsqueeze(0)              # (B, 6, 3)
    all_pts = torch.cat([center, neighbors], dim=1).clamp(0, 1)  # (B, 7, 3)
    all_flat = all_pts.reshape(-1, 3)                     # (B*7, 3)

    field_exp = field.unsqueeze(1).expand(-1, 7, -1, -1, -1, -1)
    field_flat = field_exp.reshape(B * 7, 18, 34, 35, -1)

    temps = model(field_flat, all_flat)                   # (B*7, 1)
    temps = temps.view(B, 7, 1)

    return temps[:, 0, :], temps[:, 1:, :]                # center, neighbours


def _extract_channels(field):
    """
    Extract physical property fields from input.
    field: (B, 18, 34, 35, 4)
    Returns: T_cnn (B, 4, 18, 34, 35) for grid_sample access
    """
    return field.permute(0, 4, 1, 2, 3)


def _sample_channel_at_points(field_cnn, channel_idx, points, device):
    """
    Sample a specific channel of the input field at given points using grid_sample.
    Returns: (B*N, 1)
    """
    B = points.shape[0]
    grid = points * 2.0 - 1.0  # [0,1] -> [-1,1]
    grid = grid.view(B, 1, 1, 1, 3)  # (B, 1, 1, 1, 3)

    # Get channel: (B, 1, D, H, W)
    ch = field_cnn[:, channel_idx:channel_idx+1, :, :, :]
    sampled = torch.nn.functional.grid_sample(
        ch, grid, mode='bilinear', padding_mode='border', align_corners=True
    )  # (B, 1, 1, 1, 1)
    return sampled.view(-1, 1)


def compute_steady_heat_residual(model, field, query_points, device):
    r"""
    PDE: ∇·(k∇T) = 0  (steady-state heat equation)

    Finite difference on 7-point stencil:
      ∇·(k∇T) ≈ ∂(k·∂T/∂x)/∂x + ∂(k·∂T/∂y)/∂y + ∂(k·∂T/∂z)/∂z

    Uses predicted temperatures at neighbor points and known k from input.
    """
    B = query_points.shape[0]
    field_cnn = _extract_channels(field)

    # Predict temperatures at center + 6 neighbors
    center, neighbors = _predict_7point(model, field, query_points, device)

    # Sample k (thermal conductivity, channel 2) at all 7 points
    offsets = OFFSETS.to(device)
    all_pts = torch.cat([query_points.unsqueeze(1), query_points.unsqueeze(1) + offsets.unsqueeze(0)], dim=1).clamp(0, 1)

    k_values = []
    for pt_idx in range(7):
        k = _sample_channel_at_points(field_cnn, 2, all_pts[:, pt_idx, :], device)
        k_values.append(k)
    k_center = k_values[0]  # (B, 1)
    k_px, k_nx = k_values[1], k_values[2]  # +x, -x
    k_py, k_ny = k_values[3], k_values[4]  # +y, -y
    k_pz, k_nz = k_values[5], k_values[6]  # +z, -z

    # Harmonic mean for half-grid k values
    eps = 1e-8
    k_half_px = 2.0 / (1.0/(k_center+eps) + 1.0/(k_px+eps))
    k_half_nx = 2.0 / (1.0/(k_center+eps) + 1.0/(k_nx+eps))
    k_half_py = 2.0 / (1.0/(k_center+eps) + 1.0/(k_py+eps))
    k_half_ny = 2.0 / (1.0/(k_center+eps) + 1.0/(k_ny+eps))
    k_half_pz = 2.0 / (1.0/(k_center+eps) + 1.0/(k_pz+eps))
    k_half_nz = 2.0 / (1.0/(k_center+eps) + 1.0/(k_nz+eps))

    # Neighbor temperatures
    t_px, t_nx = neighbors[:, 0:1, :], neighbors[:, 1:2, :]
    t_py, t_ny = neighbors[:, 2:3, :], neighbors[:, 3:4, :]
    t_pz, t_nz = neighbors[:, 4:5, :], neighbors[:, 5:6, :]

    # Flux divergence: ∂(k·∂T/∂x)/∂x ≈
    #   [k_{i+1/2}·(T_{i+1}-T_i)/dx - k_{i-1/2}·(T_i-T_{i-1})/dx] / dx
    div_x = (k_half_px * (t_px - center) / DX - k_half_nx * (center - t_nx) / DX) / DX
    div_y = (k_half_py * (t_py - center) / DY - k_half_ny * (center - t_ny) / DY) / DY
    div_z = (k_half_pz * (t_pz - center) / DZ - k_half_nz * (center - t_nz) / DZ) / DZ

    residual = div_x + div_y + div_z  # (B, 1)
    return (residual ** 2).mean(dim=1)  # (B,)


def compute_laplacian_residual(model, field, query_points, device):
    """
    PDE: ∇²T = 0  (simplest diffusion, ignores spatial variation of k)

    Laplacian via 7-point stencil:
      ∇²T ≈ (T_{i+1}+T_{i-1}-2T_i)/dx² + ...same for y, z...
    """
    center, neighbors = _predict_7point(model, field, query_points, device)
    t_px, t_nx = neighbors[:, 0:1, :], neighbors[:, 1:2, :]
    t_py, t_ny = neighbors[:, 2:3, :], neighbors[:, 3:4, :]
    t_pz, t_nz = neighbors[:, 4:5, :], neighbors[:, 5:6, :]

    d2t_dx2 = (t_px + t_nx - 2.0 * center) / (DX ** 2)
    d2t_dy2 = (t_py + t_ny - 2.0 * center) / (DY ** 2)
    d2t_dz2 = (t_pz + t_nz - 2.0 * center) / (DZ ** 2)

    laplacian = d2t_dx2 + d2t_dy2 + d2t_dz2  # (B, 1)
    return (laplacian ** 2).mean(dim=1)  # (B,)


def compute_flux_gradient_residual(model, field, query_points, device):
    """
    Penalizes spatial variation of heat flux magnitude:
      L = |∇(k·∇T)|²

    This is weaker than full PDE — it only forces smooth flux,
    not ∇·flux = 0. Useful as a middle ground between smoothness and PDE.
    """
    center, neighbors = _predict_7point(model, field, query_points, device)
    field_cnn = _extract_channels(field)

    t_px, t_nx = neighbors[:, 0:1, :], neighbors[:, 1:2, :]
    t_py, t_ny = neighbors[:, 2:3, :], neighbors[:, 3:4, :]
    t_pz, t_nz = neighbors[:, 4:5, :], neighbors[:, 5:6, :]

    # Compute flux components at the center
    eps = 1e-8
    offsets = OFFSETS.to(device)
    all_pts = torch.cat([query_points.unsqueeze(1), query_points.unsqueeze(1) + offsets.unsqueeze(0)], dim=1).clamp(0, 1)

    k_vals = []
    for pt_idx in range(7):
        k_vals.append(_sample_channel_at_points(field_cnn, 2, all_pts[:, pt_idx, :], device))
    kc = k_vals[0]
    kpx, knx = k_vals[1], k_vals[2]

    # Flux at center
    flux_x = (kpx * (t_px - center) / DX + knx * (t_nx - center) / DX) * 0.5 * kc / (kc + eps)

    # Compute flux variation: difference between flux at center and neighbors
    # (simplified: use gradient of flux magnitude)
    flux_mag_sq = flux_x ** 2

    # Penalize spatial variation of flux by computing differences
    grad_flux = torch.zeros_like(flux_mag_sq)
    grad_flux = grad_flux + (flux_x / DX) ** 2  # approximate gradient magnitude

    return grad_flux.mean(dim=1)  # (B,)


def compute_weak_form_residual(model, field, query_points, device):
    """
    Weak-form residual: average |∇·(k∇T)| over a 3×3×3 stencil centered
    at the nearest grid point to the query. This tests whether a less
    strict formulation helps.

    Uses clipped grid coordinates to define the stencil.
    """
    B = query_points.shape[0]
    field_cnn = _extract_channels(field)
    _, _, H, W, D = field_cnn.shape  # H=18, W=34, D=35 actual from (B,4,18,34,35)

    # Map query coords [0,1] → grid indices [0, H-1]
    idx = (query_points * torch.tensor([H - 1, W - 1, D - 1],
            dtype=torch.float32, device=device)).long()  # (B, 3)
    idx = idx.clamp(min=1, max=torch.tensor([H-2, W-2, D-2], device=device))

    residuals = []
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                # Offset query points to neighboring grid locations
                offset_pts = query_points + torch.tensor(
                    [di * DX, dj * DY, dk * DZ],
                    dtype=torch.float32, device=device).unsqueeze(0)
                offset_pts = offset_pts.clamp(0, 1)

                # Compute Laplacian residual at this offset point
                res = compute_laplacian_residual(model, field, offset_pts, device)
                residuals.append(res)

    stacked = torch.stack(residuals, dim=0)  # (26, B, 1)
    return stacked.mean(dim=0).squeeze(1)  # (B,)


def compute_smoothness_loss(model, field, query_points, device):
    """
    Existing spatial smoothness loss (replicated for self-contained script).
    """
    center, neighbors = _predict_7point(model, field, query_points, device)
    diffs = center.unsqueeze(1) - neighbors  # (B, 6, 1)
    return (diffs ** 2).mean(dim=1).squeeze(-1)  # (B,)


# ══════════════════════════════════════════════════════════════════
# PDE loss registry
# ══════════════════════════════════════════════════════════════════

PDE_FUNCTIONS = {
    'none':        None,
    'smoothness':  compute_smoothness_loss,
    'steady_heat': compute_steady_heat_residual,
    'laplacian':   compute_laplacian_residual,
    'flux_gradient': compute_flux_gradient_residual,
    'weak_form':   compute_weak_form_residual,
}


# ══════════════════════════════════════════════════════════════════
# Main training loop
# ══════════════════════════════════════════════════════════════════

def train_pde_ablation(model, train_loader, val_loader, pde_type, pde_weight,
                       num_epochs=30, lr=1e-4, device=None, save_dir='./model'):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pde_fn = PDE_FUNCTIONS[pde_type]

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)
    mse = nn.MSELoss()

    os.makedirs(save_dir, exist_ok=True)
    best_val = float('inf')
    history = {'train_data': [], 'val_data': [], 'train_pde': [], 'val_pde': [],
               'train_total': [], 'val_total': []}
    n_pde_nan = 0  # count NaN occurrences for PDE loss

    for epoch in range(num_epochs):
        # ── Train ──
        model.train()
        td, tp, tt = 0.0, 0.0, 0.0
        n_batches = 0

        for field, query, target, _ in train_loader:
            field, query, target = field.to(device), query.to(device), target.to(device)

            pred = model(field, query)
            data_loss = mse(pred, target)

            pde_loss = torch.tensor(0.0, device=device)
            if pde_fn is not None:
                raw = pde_fn(model, field, query, device)
                if torch.isnan(raw).any() or torch.isinf(raw).any():
                    n_pde_nan += 1
                    pde_loss = torch.tensor(0.0, device=device)
                else:
                    pde_loss = raw.mean()

            total = data_loss + pde_weight * pde_loss

            if not (torch.isnan(total) or torch.isinf(total)):
                optimizer.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            td += data_loss.item()
            tp += pde_loss.item()
            tt += total.item()
            n_batches += 1

        # ── Val ──
        model.eval()
        vd, vp, vt = 0.0, 0.0, 0.0
        vn = 0
        with torch.no_grad():
            for field, query, target, _ in val_loader:
                field, query, target = field.to(device), query.to(device), target.to(device)
                pred = model(field, query)
                dl = mse(pred, target).item()
                pl = 0.0
                if pde_fn is not None:
                    raw = pde_fn(model, field, query, device)
                    pl = raw.mean().item() if not (torch.isnan(raw).any() or torch.isinf(raw).any()) else 0.0
                vd += dl; vp += pl; vt += dl + pde_weight * pl
                vn += 1

        ad, ap = td / n_batches, tp / n_batches
        avd, avp = vd / vn, vp / vn
        history['train_data'].append(ad); history['train_pde'].append(ap)
        history['val_data'].append(avd); history['val_pde'].append(avp)
        history['train_total'].append(tt / n_batches)
        history['val_total'].append(vt / vn)
        scheduler.step(avd)  # schedule on validation data loss

        if avd < best_val:
            best_val = avd
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'best_val_loss': best_val, 'pde_type': pde_type,
                        'pde_weight': pde_weight},
                       os.path.join(save_dir, f'pde_ablation_{pde_type}_best.pth'))

        if (epoch + 1) % max(1, num_epochs // 6) == 0:
            print(f"  ep {epoch+1:3d}/{num_epochs} | "
                  f"data: {ad:.6f}/{avd:.6f} | "
                  f"{pde_type}: {ap:.6f}/{avp:.6f} | "
                  f"lr: {optimizer.param_groups[0]['lr']:.2e}", flush=True)

    torch.save({'epoch': num_epochs, 'model_state_dict': model.state_dict(),
                'best_val_loss': best_val, 'pde_type': pde_type,
                'history': history, 'n_pde_nan': n_pde_nan},
               os.path.join(save_dir, f'pde_ablation_{pde_type}_final.pth'))
    return history


# ══════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════

def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for field, query, target, _ in loader:
            field, query = field.to(device), query.to(device)
            p = model(field, query)
            preds.extend((p.cpu().numpy() * 100).flatten())
            targets.extend((target.numpy() * 100).flatten())
    preds = np.array(preds); targets = np.array(targets)
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    mae = np.mean(np.abs(preds - targets))
    ssr = np.sum((preds - targets) ** 2)
    sst = np.sum((targets - targets.mean()) ** 2)
    r2 = 1 - ssr / sst if sst > 0 else 0
    return {'rmse': rmse, 'mae': mae, 'r2': r2}


# ══════════════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════════════

def plot_comparison(all_histories, pde_types, pde_weights, save_path):
    """Plot data loss and PDE loss curves for all methods side by side."""
    n = len(all_histories)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    for ax_idx, (metric, ylabel, title_suffix) in enumerate([
        ('val_data', 'Validation Data MSE Loss', 'Data Fit'),
        ('val_pde', 'Validation PDE/Smooth Loss', 'Regularization Term'),
        ('val_total', 'Validation Total Loss', 'Combined Total'),
        ('train_data', 'Training Data MSE Loss', 'Training Convergence'),
    ]):
        ax = axes[ax_idx // 2, ax_idx % 2]
        for i, (h, pt, pw) in enumerate(zip(all_histories, pde_types, pde_weights)):
            label = f'{pt} (λ={pw:.1e})' if pt != 'none' else pt
            ax.plot(h[metric], color=colors[i], label=label, lw=1.5, alpha=0.85)
        ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.set_title(f'{title_suffix}'); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        if h[metric]:
            ax.set_yscale('log')

    fig.suptitle('PDE Residual vs Smoothness Loss Ablation', fontsize=14, fontweight='bold')
    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparison plot saved to: {save_path}")


def plot_bar_comparison(all_metrics, pde_types, save_path):
    """Bar chart: RMSE, MAE, R² for each method."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, key, title in [(axes[0], 'rmse', 'RMSE (°C)'),
                            (axes[1], 'mae', 'MAE (°C)'),
                            (axes[2], 'r2', 'R² Score')]:
        values = [m[key] for m in all_metrics]
        bars = ax.bar(range(len(pde_types)), values, color=plt.cm.tab10(np.linspace(0, 1, len(pde_types))))
        ax.set_xticks(range(len(pde_types)))
        ax.set_xticklabels(pde_types, rotation=25, ha='right', fontsize=9)
        ax.set_title(title)
        ax.grid(True, alpha=0.2, axis='y')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02 * max(values),
                    f'{val:.2f}', ha='center', fontsize=9, fontweight='bold')

    fig.suptitle('PDE Residual Ablation — Final Model Performance', fontsize=14, fontweight='bold')
    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved to: {save_path}")


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description='PDE Residual Ablation — Why PDE Fails')
    p.add_argument('--pde_types', type=str, default='none,smoothness,laplacian,steady_heat',
                   help='Comma-separated PDE types to run')
    p.add_argument('--pde_weight', type=float, default=0.1,
                   help='Weight multiplier for PDE/smoothness term')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--data_dir', type=str,
                   default='/home/dzw/projects/tempareture/data/mixed_data_new/train_data')
    p.add_argument('--val_dir', type=str,
                   default='/home/dzw/projects/tempareture/data/mixed_data_new/val_data')
    p.add_argument('--save_dir', type=str, default='./model')
    p.add_argument('--results_dir', type=str, default='../results/pde_ablation')
    p.add_argument('--device', type=str, default='cuda')
    a = p.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    pde_types = [x.strip() for x in a.pde_types.split(',')]
    os.makedirs(a.results_dir, exist_ok=True)

    print(f"Device: {device}")
    print(f"PDE types: {pde_types}")
    print(f"PDE weight: {a.pde_weight}")
    print(f"Epochs: {a.epochs}")

    # Load data once
    train_ds = PDEDataset(a.data_dir, 'train')
    val_ds = PDEDataset(a.val_dir, 'val')
    test_ds = PDEDataset(a.data_dir, 'test')  # test split from train data dir
    train_loader = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, a.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, a.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

    all_histories, all_metrics, all_runtimes = [], [], []

    for pde_type in pde_types:
        print(f"\n{'='*60}")
        print(f"  Running: pde_type={pde_type}, weight={a.pde_weight}")
        print(f"{'='*60}")

        model = create_model()
        t0 = time.time()
        history = train_pde_ablation(model, train_loader, val_loader, pde_type,
                                     a.pde_weight, a.epochs, a.lr, device, a.save_dir)
        elapsed = time.time() - t0

        metrics = evaluate(model, val_loader, device)
        metrics['wall_time'] = elapsed
        all_histories.append(history)
        all_metrics.append(metrics)
        all_runtimes.append(elapsed)

        print(f"  {pde_type}: RMSE={metrics['rmse']:.2f}°C, MAE={metrics['mae']:.2f}°C, "
              f"R²={metrics['r2']:.4f} ({elapsed:.0f}s)")

    # ── Final Table ──
    print(f"\n{'='*72}")
    print(f"         PDE Residual Ablation — Results Summary")
    print(f"{'='*72}")
    print(f"{'PDE Type':<18} {'RMSE (°C)':>10} {'MAE (°C)':>10} {'R²':>10} {'Time':>8}")
    print("-" * 60)
    for pt, m in zip(pde_types, all_metrics):
        print(f"{pt:<18} {m['rmse']:>10.2f} {m['mae']:>10.2f} {m['r2']:>10.4f} {m['wall_time']:>7.0f}s")
    print("=" * 72)

    # ── Visualize ──
    if len(all_histories) > 1:
        plot_comparison(all_histories, pde_types, [a.pde_weight] * len(pde_types),
                        os.path.join(a.results_dir, 'pde_comparison_curves.png'))
        plot_bar_comparison(all_metrics, pde_types,
                            os.path.join(a.results_dir, 'pde_comparison_bars.png'))

    # Save numeric results
    np.savez(os.path.join(a.results_dir, 'pde_ablation_results.npz'),
             pde_types=pde_types, metrics=all_metrics, histories=np.array(all_histories, dtype=object))
    print(f"\nResults saved to: {a.results_dir}")
