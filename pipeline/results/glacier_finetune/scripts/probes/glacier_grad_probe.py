"""Probe only: can GLACIER's intensity stage be trained with the vendored code, and how long is a step on this CPU?
Reads the cleaned table and the release checkpoint; writes nothing."""
import contextlib, sys, time
sys.path.insert(0, '/home/dean/mass-spec')
import numpy as np, torch
import pyarrow.dataset as pads, pyarrow.compute as pc
from pipeline import glacier as G

THREADS = 8
torch.set_num_threads(THREADS)
model = G.load('/home/dean/mass-spec/build/glacier/glacier_msg.ckpt', threads=THREADS)
net = model if isinstance(model, torch.nn.Module) else next(v for v in vars(model).values() if isinstance(v, torch.nn.Module))
net.eval(); net._predict_prepared = True
groups = {}
for n, p in net.named_parameters():
    top = n.split('.')[0]
    groups[top] = groups.get(top, 0) + p.numel()
print('parameters by module:', {k: v for k, v in sorted(groups.items(), key=lambda x: -x[1])})
train_names = [n for n, _ in net.named_parameters() if n.startswith(('inten', 'output_map', 'adduct_embedder', 'instrument_embedder', 'collision'))]
for n, p in net.named_parameters():
    p.requires_grad_(n in train_names)
print('trainable (intensity stage and the adduct, energy and instrument embeddings):', sum(p.numel() for p in net.parameters() if p.requires_grad))

t = pads.dataset('/home/dean/mass-spec/build/clean/combined.parquet').to_table(
    columns=['normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev', 'precursor_mz'],
    filter=(pc.field('adduct') == '[M+H]+') & (pc.field('ingest_lib') == 'mona_natural_products:VF-NPL-QE')).to_pandas()
t = t[t.collision_energy_ev.notna() & (t.precursor_mz < 700)].copy(); t['collision_energy_ev'] = [float(np.mean(x)) for x in t.collision_energy_ev]; t = t[np.isfinite(t.collision_energy_ev)].drop_duplicates('normalized_smiles').head(32)
print('spectra for the probe:', len(t))

def loss_of(rows):
    smi = rows.normalized_smiles.tolist()
    with contextlib.ExitStack() as st:
        orig = torch.inference_mode
        torch.inference_mode = lambda *a, **k: contextlib.nullcontext()  # predict_mol wraps its forward in inference_mode
        try:
            out = net.predict_mol(smi, rows.collision_energy_ev.astype(float).tolist(), ['[M+H]+'] * len(smi), 'cpu', instrument=['QTOF'] * len(smi))
        finally:
            torch.inference_mode = orig
    losses = []
    for spec, mz, it in zip(out['spec'], rows.ms2_mzs, rows.ms2_normalized_intensities):
        pm, pi = spec[:, 0].float(), spec[:, 1].float()
        k = pm > 0
        b = torch.clamp((pm[k] / 0.01).long(), 0, 149999)
        pred = torch.zeros(150000).index_add(0, b, pi[k])
        tgt = torch.zeros(150000).index_add(0, torch.clamp(torch.tensor(np.asarray(mz) / 0.01).long(), 0, 149999), torch.tensor(np.sqrt(np.asarray(it, float)), dtype=torch.float))
        # one bin of slack on each side, as a matching tolerance
        pred3 = pred + torch.roll(pred, 1) + torch.roll(pred, -1)
        losses.append(1 - (pred3 * tgt).sum() / (pred.norm() * tgt.norm() + 1e-9))
    return torch.stack(losses).mean()

opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
for step in range(4):
    rows = t.iloc[(step % 2) * 16:(step % 2) * 16 + 16]
    t0 = time.time(); loss = loss_of(rows); t1 = time.time()
    opt.zero_grad(); loss.backward(); t2 = time.time()
    g = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    opt.step()
    print(f'step {step}: 16 spectra, loss {float(loss):.4f}, forward {t1 - t0:.1f} s, backward {t2 - t1:.1f} s, gradient sum {g:.3g}', flush=True)
