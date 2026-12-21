import json, numpy as np, torch, torch.nn as nn

class BeyondTheCanopyNet(nn.Module):
    def __init__(self, audio_dim=768, img_dim=512, ctx_dim=17, hidden_dim=256, num_classes=100):
        super().__init__()
        self.audio_proj = nn.Sequential(nn.Linear(audio_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2))
        self.img_proj   = nn.Sequential(nn.Linear(img_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2))
        self.ctx_proj   = nn.Sequential(nn.Linear(ctx_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.gate_net   = nn.Linear(hidden_dim * 2 + 64 + 2, 3)
        self.audio_head = nn.Linear(hidden_dim, num_classes)
        self.img_head   = nn.Linear(hidden_dim, num_classes)
        self.fusion_mlp = nn.Sequential(nn.Linear(hidden_dim + 64, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.25))
        self.species_head  = nn.Linear(hidden_dim, num_classes)
        self.bio_gate_head = nn.Linear(hidden_dim, 1)

    def forward(self, a_emb, i_emb, c_vec, m_a, m_i):
        h_a = self.audio_proj(a_emb) * m_a.unsqueeze(-1)
        h_i = self.img_proj(i_emb) * m_i.unsqueeze(-1)
        h_c = self.ctx_proj(c_vec)
        gate_logits = self.gate_net(torch.cat([h_a, h_i, h_c, m_a.unsqueeze(-1), m_i.unsqueeze(-1)], dim=-1))
        gate_logits[:, 0] = gate_logits[:, 0].masked_fill(m_a < 0.5, -1e9)
        gate_logits[:, 1] = gate_logits[:, 1].masked_fill(m_i < 0.5, -1e9)
        w = torch.softmax(gate_logits, dim=-1)
        fused = self.fusion_mlp(torch.cat([w[:, 0:1]*h_a + w[:, 1:2]*h_i, h_c], dim=-1))
        return self.species_head(fused), self.bio_gate_head(fused).squeeze(-1), fused, w

def load_bundle(bundle_dir, device="cpu"):
    with open(f"{bundle_dir}/model_config.json") as f: cfg = json.load(f)
    stats = np.load(f"{bundle_dir}/openset_stats.npz")
    net = BeyondTheCanopyNet(cfg["audio_dim"], cfg["img_dim"], cfg["ctx_dim"], cfg["hidden_dim"], cfg["num_classes"]).to(device)
    net.load_state_dict(torch.load(f"{bundle_dir}/beyond_the_canopy_weights.pt", map_location=device))
    net.eval()
    return net, cfg, stats
