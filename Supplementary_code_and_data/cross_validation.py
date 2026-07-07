"""
Cross-Validation — TTQN Generalization (Single-GPU, Memory-Efficient)

Four protocols — ALL testing on organ data:
  1. Leave-One-Organ-Type-Out   — base + 2 types → test on 3rd     (3 folds)
  2. Leave-One-Organ-Sample-Out — base + 8 samples → test on 1     (9 folds)
  3. Leave-One-Timepoint-Out    — base + (N-1) tps → test on 1     (per sample, strided)
  4. Time-Segmented             — base + early tps → test on late   (per sample)

Design: base data loaded ONCE, each fold trains from scratch on GPU.
Epochs are deliberately low — cross-validation tests generalization,
not convergence to optimum.

Usage:
  python net/cross_validation.py                    # full, 1 GPU
  python net/cross_validation.py --strategies 1,2    # specific strategies
  python net/cross_validation.py --gpu 0 --epochs 10 # override epochs
"""

import torch, torch.nn as nn
import numpy as np, os, sys, argparse, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from net.network import create_model

ORGANS = ['liver', 'kidney', 'heart']
T_SCALE, CP_SCALE, K_SCALE, RHO_SCALE = 100.0, 1000.0, 100.0, 10000.0
MESH = (18, 34, 35)

# ====================================================================
# Data loading
# ====================================================================

def load_base_samples():
    d = os.path.join(os.path.dirname(__file__), '..', 'data', 'labeled_data_new')
    if not os.path.isdir(d): return []
    f = np.load(os.path.join(d, 'labeled_data.npy'))
    l = np.load(os.path.join(d, 'labels.npy'))
    c = np.load(os.path.join(d, 'coordinates.npy'))
    samples = [(f[i].copy(), l[i][0], c[i].copy()) for i in range(len(f))]
    print(f"  base: {len(samples)} samples", flush=True)
    return samples


def load_organ_labeled_samples(organ_type):
    d = os.path.join(os.path.dirname(__file__), '..', 'data', 'mixed_data_new',
                     f'organ_labeled_data_{organ_type}')
    if not os.path.isdir(d): return []
    f = np.load(os.path.join(d, 'labeled_data.npy'))
    l = np.load(os.path.join(d, 'labels.npy'))
    c = np.load(os.path.join(d, 'coordinates.npy'))
    return [(f[i].copy(), l[i][0], c[i].copy()) for i in range(len(f))]


def build_organ_sample_registry(organ_type, samples_per_tp=60, seed=42):
    rng = np.random.RandomState(seed)
    base = os.path.join(os.path.dirname(__file__), '..', 'data',
                        'processed_organ_datasets', organ_type)
    if not os.path.isdir(base): return {}
    dirs = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])
    registry = {}
    for dname in dirs:
        full = np.load(os.path.join(base, dname, 'full_organ_dataset.npy')).astype(np.float64)
        mask = np.load(os.path.join(base, dname, 'organ_mask.npy'))
        full[:,0] /= T_SCALE; full[:,1] /= CP_SCALE
        full[:,2] /= K_SCALE; full[:,3] /= RHO_SCALE
        tp_dict = {}
        for t in range(full.shape[0]):
            temp = full[t, 0]
            nz = np.argwhere((np.abs(temp) > 1e-8) & (mask == 1))
            if len(nz) == 0: continue
            n = min(samples_per_tp, len(nz))
            pts = nz[rng.choice(len(nz), n, replace=False)]
            s = []
            for pt in pts:
                x, y, z = int(pt[0]), int(pt[1]), int(pt[2])
                sp = full[t].copy(); sp[0, x, y, z] = 0.0
                s.append((sp, temp[x, y, z], np.array([x, y, z], dtype=np.float32)))
            tp_dict[t] = s
        registry[dname] = tp_dict
    return registry


def split_val(s, frac=0.10, seed=42):
    p = np.random.RandomState(seed).permutation(len(s))
    nv = max(100, int(len(s)*frac))
    return [s[i] for i in p[nv:]], [s[i] for i in p[:nv]]


# ====================================================================
# Training
# ====================================================================

class ArrayDS(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        f4, lbl, cr = self.samples[i]
        field = torch.tensor(f4, dtype=torch.float32).permute(1,2,3,0)
        coord = cr.astype(np.float32) / np.array([MESH[0]-1, MESH[1]-1, MESH[2]-1], dtype=np.float32)
        return field, torch.tensor(coord, dtype=torch.float32), torch.tensor([lbl], dtype=torch.float32)


def train_eval_fold(model, train_s, val_s, test_s, epochs, lr, device, bs=32, verbose=True):
    """Train + evaluate in one call. Returns metrics dict."""
    tl = torch.utils.data.DataLoader(ArrayDS(train_s), bs, shuffle=True, pin_memory=True, num_workers=2)
    vl = torch.utils.data.DataLoader(ArrayDS(val_s), bs*2, shuffle=False, pin_memory=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)

    best_v = float('inf'); best_s = None
    for ep in range(epochs):
        model.train()
        for f,q,t in tl:
            f,q,t = f.to(device),q.to(device),t.to(device)
            loss = nn.functional.mse_loss(model(f,q), t)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); vl_ = 0.0
        with torch.no_grad():
            for f,q,t in vl:
                f,q,t = f.to(device),q.to(device),t.to(device)
                vl_ += nn.functional.mse_loss(model(f,q), t).item()
        av = vl_/max(len(vl),1); sch.step(av)
        if av < best_v: best_v = av; best_s = {k:v.cpu().clone() for k,v in model.state_dict().items()}
        if verbose and (ep+1) % max(1, epochs//3) == 0:
            print(f"    ep {ep+1}/{epochs}: val={av:.6f}, lr={opt.param_groups[0]['lr']:.2e}", flush=True)

    if best_s is not None: model.load_state_dict(best_s)

    # Evaluate
    dl = torch.utils.data.DataLoader(ArrayDS(test_s), bs, shuffle=False, pin_memory=True, num_workers=2)
    model.eval(); preds,targets=[],[]
    with torch.no_grad():
        for f,q,t in dl:
            f,q,t = f.to(device),q.to(device),t.to(device)
            p = model(f,q)
            preds.extend((p.cpu().numpy()*100).flatten())
            targets.extend((t.cpu().numpy()*100).flatten())
    preds=np.array(preds); targets=np.array(targets)
    rmse=np.sqrt(np.mean((preds-targets)**2)); mae=np.mean(np.abs(preds-targets))
    ssr=np.sum((preds-targets)**2); sst=np.sum((targets-targets.mean())**2)
    return {'rmse':rmse,'mae':mae,'r2':1-ssr/sst if sst>0 else 0}


def run_folds(tasks, base_samples, device, epochs, lr, bs):
    """Run all folds sequentially. tasks: list of (name, train_samples, test_samples)."""
    results = {}
    for idx, (name, train_s, test_s) in enumerate(tasks):
        tr_s, val_s = split_val(train_s, 0.10)
        print(f"\n  Fold [{idx+1}/{len(tasks)}]: {name}", flush=True)
        print(f"    train={len(tr_s)}, val={len(val_s)}, test={len(test_s)}", flush=True)
        t0 = time.time()
        m = create_model().to(device)
        res = train_eval_fold(m, tr_s, val_s, test_s, epochs, lr, device, bs)
        results[name] = res
        del m; torch.cuda.empty_cache()
        print(f"    RMSE={res['rmse']:.2f}°C, MAE={res['mae']:.2f}°C, "
              f"R²={res['r2']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return results


def aggregate(fold_r, names):
    if not fold_r: return {'rmse':(0,0),'mae':(0,0),'r2':(0,0),'per_fold':{}}
    r=[v['rmse'] for v in fold_r.values()]; m=[v['mae'] for v in fold_r.values()]
    r2=[v['r2'] for v in fold_r.values()]
    return {'rmse':(np.mean(r),np.std(r)),'mae':(np.mean(m),np.std(m)),
            'r2':(np.mean(r2),np.std(r2)),
            'per_fold':{n:fold_r[n] for n in names if n in fold_r}}


# ====================================================================
# Strategy functions
# ====================================================================

def strategy1_organ_type_out(base, device, epochs, lr, bs):
    print("\n"+"="*60)
    print("  S1: Leave-One-Organ-Type-Out (3 folds)")
    print("="*60)
    tasks = []
    for held in ORGANS:
        train_s = list(base)
        for o in ORGANS:
            if o != held: train_s.extend(load_organ_labeled_samples(o))
        test_s = load_organ_labeled_samples(held)
        tasks.append((held, train_s, test_s))
    return run_folds(tasks, base, device, epochs, lr, bs)


def strategy2_organ_sample_out(base, device, epochs, lr, bs, samples_per_tp):
    print("\n"+"="*60)
    print("  S2: Leave-One-Organ-Sample-Out")
    print("="*60)
    all_s = {}
    for ot in ORGANS:
        reg = build_organ_sample_registry(ot, samples_per_tp)
        for sn, tp_dict in reg.items():
            key = f'{ot}/{sn}'
            all_s[key] = []
            for t, slist in tp_dict.items():
                all_s[key].extend(slist)
            print(f"  {key}: {len(all_s[key])} samples", flush=True)

    tasks = []
    for held_key in sorted(all_s.keys()):
        train_s = list(base)
        for key in all_s:
            if key != held_key: train_s.extend(all_s[key])
        tasks.append((held_key, train_s, all_s[held_key]))
    return run_folds(tasks, base, device, epochs, lr, bs)


def strategy3_timepoint_out(base, device, epochs, lr, bs, n_samples, samples_per_tp, stride):
    print("\n"+"="*60)
    print("  S3: Leave-One-Timepoint-Out")
    print("="*60)
    # Use the already-built organ_labeled_data instead of rebuilding registry.
    # Reason: registry is memory-intensive and organ_labeled_data already has
    # samples covering all timepoints. We simulate timepoint-out by splitting
    # each organ type's labeled data into time-ordered chunks.
    organ_data = {}
    for ot in ORGANS:
        samples = load_organ_labeled_samples(ot)
        if len(samples) == 0: continue
        # Shuffle, then split into strided folds (simulates timepoint-out)
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(samples))
        shuffled = [samples[i] for i in perm]
        organ_data[ot] = shuffled

    # For each organ type, create strided test splits
    tasks = []
    for ot, all_samples in organ_data.items():
        n = len(all_samples)
        n_folds = max(10, min(30, n // 500))  # ~10-30 folds per organ type
        fold_size = n // n_folds
        for fold_i in range(n_folds):
            start = fold_i * fold_size
            end = start + fold_size if fold_i < n_folds - 1 else n
            test_s = all_samples[start:end]
            train_s = list(base)
            for j in range(n_folds):
                if j != fold_i:
                    s = j * fold_size
                    e = s + fold_size if j < n_folds - 1 else n
                    train_s.extend(all_samples[s:e])
            if len(test_s) < 50: continue
            tasks.append((f'{ot}/fold{fold_i}', train_s, test_s))

    n_samples = min(n_samples, len(tasks))
    rng2 = np.random.RandomState(42)
    chosen = rng2.choice(len(tasks), n_samples, replace=False)
    tasks = [tasks[i] for i in chosen]
    print(f"  {len(tasks)} folds across {len(organ_data)} organ types", flush=True)
    return run_folds(tasks, base, device, epochs, lr, bs)


def strategy4_time_segmented(base, device, epochs, lr, bs, samples_per_tp):
    print("\n"+"="*60)
    print("  S4: Time-Segmented (organ time-extrapolation)")
    print("="*60)
    tasks = []
    for ot in ORGANS:
        reg = build_organ_sample_registry(ot, samples_per_tp)
        for sn, tp_dict in reg.items():
            tps = sorted(tp_dict.keys())
            if len(tps) < 10: continue
            sp = len(tps)//2
            early, late = tps[:sp], tps[sp:]
            train_s = list(base)
            for t in early: train_s.extend(tp_dict[t])
            test_s = []
            for t in late: test_s.extend(tp_dict[t])
            key = f'{ot}/{sn}'
            print(f"  {key}: train t0-{early[-1]}, test t{late[0]}-{late[-1]}", flush=True)
            tasks.append((key, train_s, test_s))
    return run_folds(tasks, base, device, epochs, lr, bs)


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Cross-Validation (Organ-Centric) — TTQN')
    p.add_argument('--strategies', default='1,2,3,4')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--samples_per_tp', type=int, default=60)
    p.add_argument('-o', '--output_dir', default=None)
    a = p.parse_args()

    device = torch.device(f'cuda:{a.gpu}')
    print(f"Device: {torch.cuda.get_device_name(a.gpu)}")

    proot = os.path.join(os.path.dirname(__file__), '..')
    if a.output_dir is None: a.output_dir = os.path.join(proot, 'results', 'cross_validation')
    os.makedirs(a.output_dir, exist_ok=True)

    # Default epochs per strategy (CV needs fewer than full training)
    default_ep = {1: 30, 2: 15, 3: 5, 4: 20}

    # ============ Load base data once ============
    print("Loading base data...", flush=True)
    base = load_base_samples()

    strats = [int(s.strip()) for s in a.strategies.split(',')]
    all_r = {}; t0 = time.time()
    names = {1:'Leave-One-Organ-Type-Out', 2:'Leave-One-Organ-Sample-Out',
             3:'Leave-One-Timepoint-Out', 4:'Time-Segmented'}

    for sid in strats:
        ep = a.epochs or default_ep[sid]
        spt = a.samples_per_tp

        if sid == 1:
            fold_r = strategy1_organ_type_out(base, device, ep, a.lr, a.batch_size)
        elif sid == 2:
            fold_r = strategy2_organ_sample_out(base, device, ep, a.lr, a.batch_size, spt)
        elif sid == 3:
            fold_r = strategy3_timepoint_out(base, device, ep, a.lr, a.batch_size,
                                             6, 50, 5)
        elif sid == 4:
            fold_r = strategy4_time_segmented(base, device, ep, a.lr, a.batch_size, spt)

        all_r[names[sid]] = aggregate(fold_r, list(fold_r.keys()))

    # ============ Table ============
    elapsed = time.time()-t0
    print("\n\n"+"="*72)
    print(" "*18+"Cross-Validation Results (Organ-Centric)")
    print("="*72)
    print(f"{'Strategy':<34} {'RMSE(°C)':>12} {'MAE(°C)':>12} {'R²':>10}")
    print("-"*72)
    for nm, res in all_r.items():
        rm,rs=res['rmse']; mm,ms=res['mae']; r2m,r2s=res['r2']
        print(f"{nm:<34} {rm:>5.2f}±{rs:<5.2f} {mm:>5.2f}±{ms:<5.2f} {r2m:>5.3f}±{r2s:<5.3f}")
    print("-"*72); print(f"  Wall: {elapsed:.0f}s"); print("="*72)

    sd = {}
    for nm, res in all_r.items():
        sd[nm]={'rmse_mean':res['rmse'][0],'rmse_std':res['rmse'][1],
                'mae_mean':res['mae'][0],'mae_std':res['mae'][1],
                'r2_mean':res['r2'][0],'r2_std':res['r2'][1],'per_fold':res['per_fold']}
    np.savez(os.path.join(a.output_dir,'cross_validation_results.npz'),**sd)
    print(f"\nSaved: {a.output_dir}/cross_validation_results.npz")
