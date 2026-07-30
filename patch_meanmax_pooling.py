from pathlib import Path

p = Path(r"gnn\train_uvnet_paper_pair_classifier_intrinsic_aux48_meanmax.py")
s = p.read_text(encoding="utf-8")

target_func = """def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    summed = (x * mask_f).sum(dim=1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return summed / denom
"""

insert_func = """def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    summed = (x * mask_f).sum(dim=1)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return summed / denom


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_expanded = mask.unsqueeze(-1)
    min_value = torch.finfo(x.dtype).min
    x_masked = x.masked_fill(~mask_expanded, min_value)
    pooled = x_masked.max(dim=1).values

    has_valid = mask.any(dim=1, keepdim=True)
    pooled = torch.where(has_valid, pooled, torch.zeros_like(pooled))
    return pooled


def masked_mean_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mean = masked_mean(x, mask)
    max_ = masked_max(x, mask)
    return torch.cat([mean, max_], dim=-1)
"""

if "def masked_mean_max" not in s:
    if target_func not in s:
        raise RuntimeError("masked_mean 함수 원문을 찾지 못했습니다.")
    s = s.replace(target_func, insert_func)

s = s.replace("pair_dim = hidden_dim * 4", "pair_dim = hidden_dim * 8")
s = s.replace("z_a = masked_mean(attn_a, mask_a)", "z_a = masked_mean_max(attn_a, mask_a)")
s = s.replace("z_b = masked_mean(attn_b, mask_b)", "z_b = masked_mean_max(attn_b, mask_b)")

p.write_text(s, encoding="utf-8")
print("Mean+Max pooling patch applied:", p)