"""INV-01.05 Phase B: exhaustive ablation sweeps of 12 GPT-2 small heads on a Modal GPU (design §6).

  modal run research/INV-01.05/gpt2_sweep.py               # pilot: 64 configurations per arm, timing and checks only
  modal run research/INV-01.05/gpt2_sweep.py --approved    # the four full sweeps → results/tables/<arm>.npz (clean commit only)

B1 calls the authors' coalition_sweep.py unchanged. B2-B4 run prompts of equal length together, so no padding exists.
Bit i of the configuration index is 1 when head i runs normally.
"""
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AUTHORS, AUTHORS_COMMIT = "https://github.com/elliottower/epistatic-circuits.git", "6e3d06881344a180c1d893d3e1f79862942cd693"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
IOI = [(3, 0), (4, 11), (5, 5), (6, 9), (7, 3), (7, 9), (8, 6), (8, 10), (9, 9), (9, 6), (10, 7), (11, 10)]
RANDOM = [(0, 3), (1, 0), (1, 10), (3, 8), (3, 9), (3, 10), (4, 8), (6, 5), (6, 10), (7, 10), (8, 1), (8, 8)]
ARMS = dict(B1=(IOI, "mean", "authors"), B2=(IOI, "mean", "ours"), B3=(IOI, "zero", "ours"), B4=(RANDOM, "mean", "ours"))
NAMES_A = ["Alice", "David", "Emma", "Frank", "Grace", "Henry", "Jack", "Kate"]       # modal_c6_coalition_sweep.py
NAMES_B = ["Bob", "Carol", "Eric", "Fiona", "George", "Helen", "Ivan", "Julia"]
AUTHORS_BATCH, BATCH, GPU_LIMIT_H = 64, 512, 5.0

image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("torch==2.6.0", "numpy==1.26.4", "tqdm==4.67.1", "transformer-lens==2.17.0",
                      "transformers==4.51.3", "typeguard==4.3.0", "matplotlib==3.9.4",          # the authors' versions
                      "pyarrow==17.0.0", "pandas==2.2.3", "datasets==3.2.0")          # unpinned by them; newer ones need NumPy 2
         .run_commands(f"git clone -q {AUTHORS} /authors && cd /authors && git checkout -q {AUTHORS_COMMIT}")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download as d; d('gpt2', revision='{GPT2_REVISION}', "
                       "allow_patterns=['*.json', '*.txt', 'model.safetensors'])\""))
app = modal.App("inv-01-05-b", image=image)


class Sweep:
    """Our evaluator: v(x) per prompt, last real token, mean over real positions only."""

    def __init__(self, model, prompts):
        import numpy as np
        import torch
        self.model, self.torch, self.np = model, torch, np
        toks = [model.to_tokens(p["text"])[0] for p in prompts]
        self.io = torch.tensor([p["correct_id"] for p in prompts], device=toks[0].device)
        self.s = torch.tensor([p["incorrect_id"] for p in prompts], device=toks[0].device)
        self.lengths = np.array([len(t) for t in toks])
        self.groups = [(np.flatnonzero(self.lengths == L), torch.stack([toks[i] for i in np.flatnonzero(self.lengths == L)]))
                       for L in np.unique(self.lengths)]

    def mean_z(self, layers):
        total, count = {L: 0.0 for L in layers}, 0
        for _, t in self.groups:
            _, cache = self.model.run_with_cache(t, names_filter=lambda n: n.endswith("attn.hook_z"))
            for L in layers:
                total[L] = total[L] + cache[f"blocks.{L}.attn.hook_z"].sum(dim=(0, 1))
            count += t.numel()
        return {L: z / count for L, z in total.items()}

    def values(self, config, heads, fill):
        """fill: {layer: [head, d_head]} of replacement outputs."""
        off = {}
        for i, (L, h) in enumerate(heads):
            if not config >> i & 1:
                off.setdefault(L, []).append(h)

        def hook_for(L, hs):
            def hook(z, hook):
                z[:, :, hs] = fill[L][hs].to(z.dtype)
                return z
            return hook
        hooks = [(f"blocks.{L}.attn.hook_z", hook_for(L, hs)) for L, hs in off.items()]
        out = self.np.zeros(len(self.io))
        for idx, t in self.groups:
            for k in range(0, len(idx), BATCH):
                j = idx[k:k + BATCH]
                last = self.model.run_with_hooks(t[k:k + BATCH], fwd_hooks=hooks)[:, -1]
                r = self.torch.arange(len(j), device=last.device)
                out[j] = (last[r, self.io[j]] - last[r, self.s[j]]).double().cpu().numpy()
        return out


def checks(model, prompts, sweep, cs, author_values):
    """Interface checks (design §8): HF model, padding, and agreement of the two evaluators where both are defined."""
    import numpy as np
    import torch
    from transformers import GPT2LMHeadModel
    hf = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION).cuda().eval()
    ref = np.zeros(len(prompts))
    for idx, t in sweep.groups:
        last = hf(t).logits[:, -1]
        r = torch.arange(len(idx), device=last.device)
        ref[idx] = (last[r, sweep.io[idx]] - last[r, sweep.s[idx]]).double().cpu().numpy()
    full = sweep.values(2 ** 12 - 1, IOI, None)
    tokens, _, _ = cs.tokenize_all(model, prompts)
    # same prompts, same replacement: the authors' evaluator on equal-length prompts against ours
    idx, _ = max(sweep.groups, key=lambda g: len(g[0]))
    sub = [prompts[i] for i in idx]
    one = Sweep(model, sub)
    fill = one.mean_z({L for L, _ in IOI})
    ours = [one.values(c, IOI, fill) for c in (0, 1234, 2730)]
    theirs = author_values(sub, (0, 1234, 2730))
    left_padded = bool((tokens[:, 1] == model.tokenizer.pad_token_id).any())
    return dict(hf_max_diff=float(np.abs(ref - full).max()), hf_mean_diff=float(abs(ref.mean() - full.mean())),
                evaluators_max_diff=float(max(np.abs(a - b).max() for a, b in zip(ours, theirs))),
                intact_mean=float(full.mean()), n_prompts=len(prompts), token_shape=list(tokens.shape), left_padded=left_padded,
                lengths={int(L): int((sweep.lengths == L).sum()) for L in np.unique(sweep.lengths)},
                read_at_padding=0 if left_padded else int((sweep.lengths < tokens.shape[1]).sum()))


@app.function(gpu="A10G", timeout=2 * 3600, max_containers=1)
def sweep_arm(arm, limit=None):
    import numpy as np
    import torch
    import transformer_lens
    from transformers import GPT2LMHeadModel
    sys.path.insert(0, "/authors/src")
    import coalition_sweep as cs
    cs.NAMES_A, cs.NAMES_B = NAMES_A, NAMES_B
    torch.set_grad_enabled(False)
    heads, ablation, source = ARMS[arm]
    hf = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", hf_model=hf, device="cuda")
    model.set_use_attn_result(source == "authors")
    model.eval()
    prompts = cs.generate_prompts("ioi", model.tokenizer)
    ours = Sweep(model, prompts)

    def author_values(ps, configs):
        tokens, io, s = cs.tokenize_all(model, ps)
        mean = cs.compute_mean_activations(model, tokens, batch_size=AUTHORS_BATCH)
        for c in configs:
            mask = np.array([c >> i & 1 for i in range(12)], dtype=bool)
            a, b = cs.evaluate_coalition_batched(model, mask, heads, tokens, io, s, "mean", mean_z=mean, batch_size=AUTHORS_BATCH)
            yield a - b

    info = checks(model, prompts, ours, cs, lambda ps, c: list(author_values(ps, c))) if arm == "B1" and limit else {}
    configs = range(2 ** 12) if limit is None else range(0, 2 ** 12, 2 ** 12 // limit)
    layers = {L for L, _ in heads}
    if source == "authors":
        rows = author_values(prompts, configs)
    else:
        fill = ours.mean_z(layers) if ablation == "mean" else {L: torch.zeros(12, 64, device="cuda") for L in layers}
        rows = (ours.values(c, heads, fill) for c in configs)
    t0 = time.time()
    table = np.array(list(rows), dtype=np.float64)
    info.update(arm=arm, configs=len(table), seconds=time.time() - t0, finite=bool(np.isfinite(table).all()),
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__))
    buf = io.BytesIO()
    if limit is None:
        np.savez_compressed(buf, values=table.astype(np.float32), mean=table.mean(1), lengths=ours.lengths,
                            texts=np.array([p["text"] for p in prompts]), heads=np.array(heads))
    return info, buf.getvalue()


@app.local_entrypoint()
def main(approved: bool = False):
    git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", ".", ":(exclude)results"))
    if approved and dirty:
        sys.exit("evaluation needs a clean commit of research/INV-01.05")
    out = HERE / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    todo = [a for a in ARMS if not approved or not (out / f"{a}.npz").exists()]
    infos = []
    for info, data in sweep_arm.map(todo, kwargs=dict(limit=None if approved else 64)):
        info.update(commit=commit, dirty=dirty)
        infos.append(info)
        print(json.dumps(info, indent=1), flush=True)
        if approved:
            (out / f"{info['arm']}.npz").write_bytes(data)
            (out / f"{info['arm']}.json").write_text(json.dumps(info, indent=1))
        if sum(i["seconds"] for i in infos) / 3600 > GPU_LIMIT_H:
            sys.exit("ABORT: GPU limit reached")
    if not approved:
        hours = sum(i["seconds"] / i["configs"] for i in infos) * 2 ** 12 / 3600
        print(f"projected GPU time of the four sweeps: {hours:.2f} h (limit {GPU_LIMIT_H} h)")
        (HERE / "results" / "pilot_b.json").write_text(json.dumps(dict(arms=infos, projected_gpu_hours=hours), indent=1))
