"""
scope_st_minimal.py
-------------------
Fast, self-supervised SCOPE-ST baseline for spatial transcriptomics.

What you get:
- FlashAttention/SDPA-based Transformer encoder (auto with PyTorch 2.x).
- Graph Diffusion Loss (batched, sparse) instead of slow Laplacian loops.
- Mixed precision (AMP) training, clean dataloader & collate.
- English comments throughout.

Notes:
- By default, domain-adversarial loss is disabled (w_adv=0.0) for speed/stability.
- You can later enable it, or add a GRL if you want adversarial adaptation.
"""


import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

# Data IO for .h5ad
import scanpy as sc
from scipy.spatial import cKDTree

# Fast graph ops (install GPU wheels that match your CUDA):
#   pip install torch-scatter torch-geometric
from torch_geometric.nn import knn_graph
from torch_scatter import scatter_add



class SpatialBagDataset(Dataset):
    """
    Build variable-length neighborhood "bags" for each center cell.
    - Precomputes neighbor indices once in __init__ to avoid KDTree calls per __getitem__.
    - Coordinates can be z-scored to help numerical stability.

    Expected in adata.obs:
        - coord_keys (e.g., 'X', 'Y') as physical coordinates per cell
        - optional batch_key (categorical) for domain id

    gene_key:
        - 'X' (adata.X) or a layer name in adata.layers
        - Data must already be normalized/log1p as you prefer.
    """
    def __init__(self,
                 h5ad_path,
                 gene_key='X',
                 coord_keys=('X', 'Y'),
                 batch_key=None,
                 n_neighbors=10,
                 radius=None,
                 include_center=True,
                 normalize_coords=True):
        self.adata = sc.read_h5ad(h5ad_path)

        # --- Expression matrix
        if gene_key == 'X':
            X = self.adata.X.A if hasattr(self.adata.X, "A") else self.adata.X
        else:
            X = self.adata.layers[gene_key]
        if not isinstance(X, np.ndarray):
            X = X.toarray()
        self.expr = X.astype(np.float32)   # (Ncells, Ngenes)

        # --- Coordinates
        self.coord = self.adata.obs[list(coord_keys)].values.astype(np.float32)
        if normalize_coords:
            # z-score per axis to avoid huge absolute magnitudes
            self.coord = (self.coord - self.coord.mean(0)) / (self.coord.std(0) + 1e-6)

        # --- Batch/domain id
        if batch_key and batch_key in self.adata.obs.columns:
            self.batch = self.adata.obs[batch_key].astype('category').cat.codes.values
        else:
            self.batch = np.zeros(len(self.adata), dtype=np.int64)

        # --- Precompute neighbor sets for every cell (either kNN or radius)
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.include_center = include_center

        self.tree = cKDTree(self.coord)
        self.neighbors = []
        if self.radius is not None:
            # radius graph (variable size)
            for i in range(len(self.coord)):
                idxs = self.tree.query_ball_point(self.coord[i], r=self.radius)
                if not include_center:
                    idxs = [j for j in idxs if j != i]
                self.neighbors.append(idxs)
        else:
            # fixed kNN (+1 to include self; we can drop it later)
            d, idxs = self.tree.query(self.coord, k=min(self.n_neighbors + 1, len(self.coord)))
            # idxs: (N, k)
            for i, row in enumerate(np.atleast_2d(idxs)):
                lst = row.tolist()
                if not include_center:
                    lst = [j for j in lst if j != i]
                self.neighbors.append(lst)

    def __len__(self):
        return len(self.expr)

    def __getitem__(self, idx):
        neighbor_idx = self.neighbors[idx]
        bag_expr = torch.tensor(self.expr[neighbor_idx], dtype=torch.float32)  # (Ni, G)
        bag_coord = torch.tensor(self.coord[neighbor_idx], dtype=torch.float32)  # (Ni, 2)
        batch_id = torch.tensor(self.batch[idx], dtype=torch.long)

        return {
            'bag_expr': bag_expr,
            'bag_coord': bag_coord,
            'center_idx': idx,
            'batch': batch_id
        }


def get_bag_dataloader(h5ad_path,
                       batch_size=32,
                       shuffle=True,
                       num_workers=8,
                       pin_memory=True,
                       persistent_workers=True,
                       **kwargs):
    """
    Helper to build a DataLoader with the pad_collate (below).
    """
    dataset = SpatialBagDataset(h5ad_path, **kwargs)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=pad_collate
    )
    return loader



def pad_collate(batch):
    """
    Pad variable-length bags to (B, Nmax, *). Also emits a mask to ignore padding.

    Input items are dicts with:
        'bag_expr': (Ni, G), 'bag_coord': (Ni, 2), 'center_idx': int, 'batch': int
    """
    bag_exprs = [b['bag_expr'] for b in batch]
    bag_coords = [b['bag_coord'] for b in batch]
    batch_ids = torch.stack([b['batch'] for b in batch])  # (B,)

    max_len = max(x.shape[0] for x in bag_exprs)
    B = len(bag_exprs)
    G = bag_exprs[0].shape[1]

    expr = torch.zeros(B, max_len, G, dtype=torch.float32)
    coord = torch.zeros(B, max_len, 2, dtype=torch.float32)
    mask = torch.zeros(B, max_len, dtype=torch.float32)
    bag_len = torch.tensor([x.shape[0] for x in bag_exprs], dtype=torch.long)

    for i, (xe, xc) in enumerate(zip(bag_exprs, bag_coords)):
        n = xe.shape[0]
        expr[i, :n] = xe
        coord[i, :n] = xc
        mask[i, :n] = 1.0

    return {
        'expr': expr,          # (B,N,G)
        'coord': coord,        # (B,N,2)
        'mask': mask,          # (B,N)
        'bag_len': bag_len,    # (B,)
        'batch_ids': batch_ids # (B,)
    }



class ExprAugment(nn.Module):
    """Gaussian noise + random gene dropout."""
    def __init__(self, noise_std=0.01, drop_prob=0.05):
        super().__init__()
        self.noise_std = noise_std
        self.drop_prob = drop_prob

    def forward(self, x, mask):
        if self.training:
            x = x + torch.randn_like(x) * self.noise_std
            if self.drop_prob > 0:
                drop = (torch.rand_like(x) < self.drop_prob).float()
                x = x * (1.0 - drop)
        return x


class CoordAugment(nn.Module):
    """Small spatial jitter for coordinates."""
    def __init__(self, jitter_std=0.01):
        super().__init__()
        self.jitter_std = jitter_std

    def forward(self, coord, mask):
        if self.training and self.jitter_std > 0:
            coord = coord + torch.randn_like(coord) * self.jitter_std
        return coord


def info_nce(z1, z2, temperature=0.1):
    """Symmetric InfoNCE between two bag embeddings."""
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
    return loss


@torch.no_grad()
def sinkhorn(logits, n_iters=3, epsilon=0.05):
    """Sinkhorn-Knopp for SwAV assignments."""
    Q = torch.exp(logits / epsilon).t()  # (M,B)
    Q /= torch.sum(Q)
    K, B = Q.shape
    r = torch.ones(K, device=logits.device) / K
    c = torch.ones(B, device=logits.device) / B
    for _ in range(n_iters):
        Q *= (r / Q.sum(1)).unsqueeze(1)
        Q *= (c / Q.sum(0)).unsqueeze(0)
    return (Q / Q.sum(0, keepdim=True)).t()  # (B,M)


def swav_loss(z, prototypes, temperature=0.2, sinkhorn_iters=3, eps=0.3):
    """Stable SwAV with clamped logits and safe Sinkhorn normalization."""
    z = F.normalize(z, dim=-1)
    p = F.normalize(prototypes, dim=-1)

    # 1) clamp logits to prevent overflow
    logits = torch.clamp(z @ p.t() / temperature, -5, 5)

    # 2) numerically safe log-softmax (no log(0))
    with torch.no_grad():
        q = sinkhorn_stable(logits, n_iters=sinkhorn_iters, epsilon=eps)

    # 3) avoid NaNs in log_softmax
    log_probs = F.log_softmax(logits, dim=-1)
    q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    loss = -torch.mean(torch.sum(q * log_probs, dim=-1))
    if torch.isnan(loss) or torch.isinf(loss):
        print("[Warning] NaN in SwAV loss - clamping to 0.")
        loss = torch.tensor(0.0, device=z.device)
    return loss, logits, q


@torch.no_grad()
def sinkhorn_stable(logits, n_iters=3, epsilon=0.3):
    """Stable Sinkhorn using log-domain normalization to avoid overflow."""
    Q = torch.exp(torch.clamp(logits / epsilon, -10, 10)).t()  # (M,B)
    Q = Q / (Q.sum() + 1e-6)
    K, B = Q.shape
    r = torch.ones(K, device=logits.device) / K
    c = torch.ones(B, device=logits.device) / B
    for _ in range(n_iters):
        Q = Q * (r / (Q.sum(1) + 1e-6)).unsqueeze(1)
        Q = Q * (c / (Q.sum(0) + 1e-6)).unsqueeze(0)
    Q = Q / (Q.sum(0, keepdim=True) + 1e-6)
    return Q.t()

def _flat_valid(x, mask):
    """
    Flatten only the valid (non-padded) tokens across all bags.
    Args:
        x: (B, N, D)
        mask: (B, N)
    Returns:
        x_valid: (M, D)
        batch_vec: (M,) indicating which bag each token came from
    """
    B, N = mask.shape
    device = x.device
    mask_flat = mask.view(-1).bool()
    x_flat = x.view(B * N, -1)[mask_flat]
    batch_vec = torch.arange(B, device=device).unsqueeze(1).repeat(1, N).view(-1)[mask_flat]
    return x_flat, batch_vec

def build_batch_knn_graph(coord, mask, k=8):
    """
    Build a batched kNN graph over valid nodes (no cross-bag edges).
    Automatically falls back to CPU if torch-cluster lacks CUDA kernels.
    Returns: edge_index (2,E), distances (E,), coords_flat (M,2)
    """
    coords_flat, batch_vec = _flat_valid(coord, mask)

    try:
        # Try normal GPU execution
        edge_index = knn_graph(coords_flat, k=k, batch=batch_vec, loop=False)
    except RuntimeError as e:
        if "Not compiled with CUDA support" in str(e):
            #print("[Warning] torch-cluster not compiled with CUDA support -> falling back to CPU knn_graph.")
            edge_index = knn_graph(coords_flat.cpu(), k=k, batch=batch_vec.cpu(), loop=False).to(coord.device)
        else:
            raise  # rethrow other unexpected errors

    row, col = edge_index
    dist2 = ((coords_flat[row] - coords_flat[col]) ** 2).sum(-1)
    distances = torch.sqrt(dist2 + 1e-12)
    return edge_index, distances, coords_flat



def graph_diffusion_loss(H, coord, mask, k=6, sigma=0.7, steps=1):
    """
    Diffusion consistency: L = ||H - P^t H||^2, with P = D^{-1}A (random walk).
    - H: (B,N,D) token embeddings
    - coord: (B,N,2)
    - mask: (B,N) 1 for valid, 0 for pad
    - k: neighbors per node
    - sigma: Gaussian kernel bandwidth
    - steps: diffusion steps (1~3 is typical)
    """
    H_flat, _ = _flat_valid(H, mask)             # (M,D)
    edge_index, distances, _ = build_batch_knn_graph(coord, mask, k=k)

    # Edge weights (Gaussian)
    w = torch.exp(- (distances ** 2) / (2 * sigma * sigma))  # (E,)
    row, col = edge_index
    deg = scatter_add(w, row, dim=0, dim_size=H_flat.size(0)) + 1e-12

    H_t = H_flat
    for _ in range(steps):
        Hw = H_t[col] * w.unsqueeze(1)               # (E,D)
        H_t = scatter_add(Hw, row, dim=0, dim_size=H_t.size(0)) / deg.unsqueeze(1)

    return torch.mean((H_t - H_flat) ** 2)

class SDPAEncoderLayer(nn.Module):
    """
    Transformer encoder block using scaled_dot_product_attention (PyTorch 2.x).
    If your GPU + build supports it, this dispatches to FlashAttention kernels.
    """
    def __init__(self, d_model, n_heads, dropout=0.1, ff_mult=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def _split_heads(self, x):
        # (B,N,D) -> (B, nH, N, dH)
        B, N, D = x.shape
        return x.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x):
        # (B, nH, N, dH) -> (B, N, D)
        B, nH, N, dH = x.shape
        return x.transpose(1, 2).contiguous().view(B, N, nH * dH)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B,N,D)
        key_padding_mask: (B,N) with 1 for valid, 0 for padding (will be inverted to bool mask)
        """
        residual = x
        x = self.norm1(x)

        Q = self._split_heads(self.q_proj(x))
        K = self._split_heads(self.k_proj(x))
        V = self._split_heads(self.v_proj(x))

        # SDPA expects boolean mask with True = mask-out.
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = ~key_padding_mask.bool().unsqueeze(1).unsqueeze(2)  # (B,1,1,N)

        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False
        )
        out = self._merge_heads(out)
        out = self.o_proj(out)

        x = residual + self.dropout(out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class GeneEncoder(nn.Module):
    """
    Token encoder over instances in each bag.
    Input is (B, N, G) with G genes per instance. We linearly project G->D first.
    """
    def __init__(self, n_genes, d_model=192, n_heads=3, n_layers=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(n_genes, d_model)
        self.layers = nn.ModuleList([
            SDPAEncoderLayer(d_model, n_heads, dropout=dropout) for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.mgm_head = nn.Linear(d_model, n_genes)  # kept for optional MGM

    def forward(self, x, attn_mask=None):
        """
        x: (B, N, G)
        attn_mask: (B, N) with 1 for valid tokens, 0 for paddings
        """
        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, key_padding_mask=attn_mask)
        h = self.out_norm(h)
        recon = self.mgm_head(h)  # not used by default, but available
        return h, recon

class BagPooling(nn.Module):
    """Attention or mean pooling to get a single embedding per bag."""
    def __init__(self, d_model, mode="attn"):
        super().__init__()
        self.mode = mode
        if mode == "attn":
            self.q = nn.Parameter(torch.randn(d_model))
        elif mode == "mean":
            pass
        else:
            raise ValueError("mode must be 'attn' or 'mean'")

    def forward(self, H, mask):
        if self.mode == "mean":
            denom = mask.sum(1, keepdim=True).clamp_min(1.0)
            return (H * mask.unsqueeze(-1)).sum(1) / denom
        # attention pooling
        q = self.q / (self.q.norm() + 1e-6)
        score = (H * q).sum(-1)                 # (B,N)
        score = score.masked_fill(mask == 0, -1e9)
        w = torch.softmax(score, dim=-1)        # (B,N)
        z = (H * w.unsqueeze(-1)).sum(1)        # (B,D)
        return z


class DomainAdversary(nn.Module):
    """
    Simple domain classifier head (no GRL by default).
    Set w_adv > 0 to include this in total loss; add GRL if you want true adversarial.
    """
    def __init__(self, d_model, n_domains):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, n_domains)
        )
    def forward(self, z):
        return self.head(z)

class ScopeST(nn.Module):
    def __init__(self, n_genes, d_model=192, n_heads=3, n_layers=2,
                 proto_num=128, n_domains=2, pooling="attn"):
        super().__init__()
        self.gene_enc = GeneEncoder(n_genes, d_model, n_heads, n_layers)
        self.pool = BagPooling(d_model, mode=pooling)
        self.prototypes = nn.Parameter(torch.randn(proto_num, d_model))
        self.adv = DomainAdversary(d_model, n_domains)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

    def encode_bag(self, expr, coord, mask):
        H, recon = self.gene_enc(expr, attn_mask=mask)     # (B,N,D)
        z_bag = self.pool(H, mask)                         # (B,D)
        z = F.normalize(self.proj(z_bag), dim=-1)          # (B,D)
        return z, H, recon

    def forward_two_views(self, v1, v2):
        z1, H1, recon1 = self.encode_bag(v1['expr'], v1['coord'], v1['mask'])
        z2, H2, recon2 = self.encode_bag(v2['expr'], v2['coord'], v2['mask'])
        return (z1, H1, recon1), (z2, H2, recon2)



def step_on_batch(model, batch, optim, cfg, device):
    model.train()
    expr = batch['expr'].to(device)
    coord = batch['coord'].to(device)
    mask  = batch['mask'].to(device)
    domains = batch['batch_ids'].to(device)
    device_type = "cuda" if "cuda" in str(device) else "cpu"

    expr_aug = ExprAugment(cfg['expr_noise'], cfg['expr_drop']).to(device)
    coord_aug = CoordAugment(cfg['coord_jitter']).to(device)

    x1, x2 = expr_aug(expr, mask), expr_aug(expr, mask)
    c1, c2 = coord_aug(coord, mask), coord_aug(coord, mask)
    v1, v2 = {'expr': x1, 'coord': c1, 'mask': mask, 'batch_ids': domains}, \
             {'expr': x2, 'coord': c2, 'mask': mask, 'batch_ids': domains}

    with torch.autocast(device_type=device_type, enabled=False):
        (z1, H1, _), (z2, H2, _) = model.forward_two_views(v1, v2)
        L_contrast = info_nce(z1, z2)
        L_swav1, _, _ = swav_loss(z1, model.prototypes)
        L_swav2, _, _ = swav_loss(z2, model.prototypes)
        L_swav = 0.5 * (L_swav1 + L_swav2)
        L_diff = graph_diffusion_loss(H1, c1, mask)
        dom_logits = model.adv(z1)
        L_adv = F.cross_entropy(dom_logits, domains)
        loss = cfg['w_contrast'] * L_contrast + cfg['w_swav'] * L_swav + cfg['w_diff'] * L_diff
        loss = loss + cfg.get('w_adv', 0.0) * L_adv

    # --- optimizer update ---
    optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optim.step()

    #print(f"L={loss.item():.4f} | NCE={L_contrast.item():.4f} | SwAV={L_swav.item():.4f} | Diff={L_diff.item():.4f}")

    return {
        'loss': float(loss.item()),
        'L_contrast': float(L_contrast.item()),
        'L_swav': float(L_swav.item()),
        'L_diff': float(L_diff.item()),
        'L_adv': float(L_adv.item())
    }




def train_scope_st(dataloader, n_genes, n_domains=2, device='cuda'):
    """
    High-level training entry.
    - Tweak cfg below for speed/quality trade-offs.
    """
    cfg = dict(
        temp=0.4,
        sink_iters=4,
        sink_eps=0.3,
        knn=6,
        lap_sigma=0.7,
        diff_steps=1,
        expr_noise=0.01,
        expr_drop=0.05,
        coord_jitter=0.005,
        w_contrast=1.0,
        w_swav=0.3,
        w_diff=0.2,
        w_adv=0.0,
        lr=5e-4,
        epochs=10,
    )
    model = ScopeST(
        n_genes=n_genes,
        d_model=192,     # reduce to 128 for more speed; raise for capacity
        n_heads=3,       # must divide d_model
        n_layers=2,
        proto_num=64,
        n_domains=n_domains,
        pooling="attn"
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)

    for epoch in range(1, cfg['epochs'] + 1):
        logs = []
        epoch_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{cfg['epochs']}", leave=False)
        for batch in epoch_bar:
            stats = step_on_batch(model, batch, optim, cfg, device)
            logs.append(stats)
            # Moving average display
            avg_loss = np.mean([s['loss'] for s in logs])
            epoch_bar.set_postfix({'Loss': f"{avg_loss:.3f}",
                                   'NCE': f"{np.mean([s['L_contrast'] for s in logs]):.3f}",
                                   'SwAV': f"{np.mean([s['L_swav'] for s in logs]):.3f}"})
        # End-of-epoch summary
        keys = logs[0].keys()
        summary = " ".join([f"{k}={np.mean([s[k] for s in logs]):.4f}" for k in keys])
        tqdm.write(f"[Epoch {epoch}] {summary}")

    return model


def parse_args():
    parser = argparse.ArgumentParser(description="SCOPE-ST: Self-supervised spatial transcriptomics encoder")
    parser.add_argument("--csv", type=str, default="t_cell_aligned.csv",
                        help="CSV listing h5ad files with a column 'path'")
    parser.add_argument("--gene-key", type=str, default="X", help="Key for expression matrix (X or layer name)")
    parser.add_argument("--coord-keys", nargs=2, default=("X", "Y"),
                        help="Two columns in obs for spatial coordinates")
    parser.add_argument("--batch-key", type=str, default="batch",
                        help="obs column for domain/batch id")
    parser.add_argument("--n-neighbors", type=int, default=8, help="kNN neighbors per cell")
    parser.add_argument("--radius", type=float, default=None, help="Radius for ball query (overrides kNN if set)")
    parser.add_argument("--exclude-center", action="store_true", help="Exclude center cell from each bag")
    parser.add_argument("--batch-size", type=int, default=64, help="Bags per batch")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--num-workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--persistent-workers", action="store_true", help="Use persistent workers for dataloader")
    parser.add_argument("--no-pin-memory", action="store_true", help="Disable pin_memory in dataloader")
    parser.add_argument("--d-model", type=int, default=192, help="Transformer hidden size")
    parser.add_argument("--n-heads", type=int, default=3, help="Transformer attention heads")
    parser.add_argument("--n-layers", type=int, default=2, help="Transformer encoder layers")
    parser.add_argument("--proto-num", type=int, default=64, help="Number of SwAV prototypes")
    parser.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'")
    parser.add_argument("--output", type=str, default="scope_st_results", help="Directory to save logs/checkpoints")
    parser.add_argument("--w-contrast", type=float, default=1.0, help="Weight for InfoNCE loss")
    parser.add_argument("--w-swav", type=float, default=0.3, help="Weight for SwAV loss")
    parser.add_argument("--w-diff", type=float, default=0.2, help="Weight for graph diffusion loss")
    parser.add_argument("--w-adv", type=float, default=0.0, help="Weight for domain adversarial loss")
    parser.add_argument("--expr-noise", type=float, default=0.01, help="Gaussian noise std for gene expression")
    parser.add_argument("--expr-drop", type=float, default=0.05, help="Random dropout probability for genes")
    parser.add_argument("--coord-jitter", type=float, default=0.005, help="Coordinate jitter std")
    return parser.parse_args()


def main():
    import pandas as pd
    import csv
    from torch.utils.data import ConcatDataset

    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "path" not in df.columns:
        raise ValueError("CSV must contain a 'path' column pointing to h5ad files.")
    h5ad_paths = df['path'].tolist()
    if len(h5ad_paths) == 0:
        raise ValueError("CSV is empty; provide at least one h5ad path.")

    print(f"Loading {len(h5ad_paths)} datasets...")
    datasets = [
        SpatialBagDataset(
            p,
            gene_key=args.gene_key,
            coord_keys=tuple(args.coord_keys),
            batch_key=args.batch_key,
            n_neighbors=args.n_neighbors,
            radius=args.radius,
            include_center=not args.exclude_center
        ) for p in h5ad_paths
    ]
    concat_dataset = ConcatDataset(datasets)

    pin_memory = not args.no_pin_memory
    persistent_workers = args.persistent_workers and args.num_workers > 0

    loader = DataLoader(
        concat_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=pad_collate
    )

    first_batch = next(iter(loader))
    n_genes = first_batch['expr'].shape[-1]
    n_domains = int(first_batch['batch_ids'].max().item() + 1)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device} | n_genes={n_genes} | n_domains={n_domains}")

    model = ScopeST(
        n_genes=n_genes,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        proto_num=args.proto_num,
        n_domains=n_domains,
        pooling="attn"
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"
    best_model_path = output_dir / "best_model.pt"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "contrast", "swav", "diff", "adv"])

    best_loss = float("inf")

    cfg = dict(
        w_contrast=args.w_contrast,
        w_swav=args.w_swav,
        w_diff=args.w_diff,
        w_adv=args.w_adv,
        expr_noise=args.expr_noise,
        expr_drop=args.expr_drop,
        coord_jitter=args.coord_jitter,
        lr=args.lr,
        epochs=args.epochs,
    )

    for epoch in range(1, cfg['epochs'] + 1):
        logs = []
        epoch_bar = tqdm(loader, desc=f"Epoch {epoch}/{cfg['epochs']}", leave=False)

        for batch in epoch_bar:
            stats = step_on_batch(model, batch, optim, cfg, device)
            logs.append(stats)

            avg_loss = np.mean([s['loss'] for s in logs])
            epoch_bar.set_postfix({
                'Loss': f"{avg_loss:.3f}",
                'NCE': f"{np.mean([s['L_contrast'] for s in logs]):.3f}",
                'SwAV': f"{np.mean([s['L_swav'] for s in logs]):.3f}"
            })

        mean_loss = np.mean([s['loss'] for s in logs])
        mean_nce = np.mean([s['L_contrast'] for s in logs])
        mean_swav = np.mean([s['L_swav'] for s in logs])
        mean_diff = np.mean([s['L_diff'] for s in logs])
        mean_adv = np.mean([s['L_adv'] for s in logs])
        tqdm.write(f"[Epoch {epoch}] loss={mean_loss:.4f} NCE={mean_nce:.4f} SwAV={mean_swav:.4f} Diff={mean_diff:.4f}")

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, mean_loss, mean_nce, mean_swav, mean_diff, mean_adv])

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "loss": mean_loss
            }, best_model_path)
            tqdm.write(f"Saved new best model (epoch {epoch}, loss={mean_loss:.4f})")

    print(f"\nTraining finished. Best model saved at: {best_model_path}")
    print(f"Training log saved to: {log_path}")


if __name__ == "__main__":
    main()
