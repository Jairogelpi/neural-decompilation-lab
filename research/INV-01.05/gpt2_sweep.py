"""INV-01.05 Phase B: exhaustive ablation sweeps of 12 GPT-2 small heads on a Modal GPU (design §6).

  modal run research/INV-01.05/gpt2_sweep.py               # pilot: 64 configurations per arm, timing and checks only
  modal run research/INV-01.05/gpt2_sweep.py --approved    # the five full sweeps → results/tables/<arm>.npz (clean commit only)

B1 calls the authors' coalition_sweep.py unchanged. B2-B5 run prompts of equal length together, so no padding exists.
Bit i of the configuration index is 1 when head i runs normally.
"""
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase_b_spec import ARMS, AUTHORS_COMMIT, CONFIGS, GPT2_REVISION, IOI, table_problems, version  # noqa: E402

AUTHORS = "https://github.com/elliottower/epistatic-circuits.git"
NAMES_A = ["Alice", "David", "Emma", "Frank", "Grace", "Henry", "Jack", "Kate"]       # modal_c6_coalition_sweep.py
NAMES_B = ["Bob", "Carol", "Eric", "Fiona", "George", "Helen", "Ivan", "Julia"]
AUTHORS_BATCH, BATCH, GPU_LIMIT_H, ARM_TIMEOUT_S = 64, 512, 5.0, 2 * 3600

image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("torch==2.6.0", "numpy==1.26.4", "tqdm==4.67.1", "transformer-lens==2.17.0",
                      "transformers==4.51.3", "typeguard==4.3.0", "matplotlib==3.9.4",          # the authors' versions
                      "pyarrow==17.0.0", "pandas==2.2.3", "datasets==3.2.0")          # unpinned by them; newer ones need NumPy 2
         .run_commands(f"git clone -q {AUTHORS} /authors && cd /authors && git checkout -q {AUTHORS_COMMIT}")
         .run_commands(f"python -c \"from huggingface_hub import snapshot_download as d; d('gpt2', revision='{GPT2_REVISION}', "
                       "allow_patterns=['*.json', '*.txt', 'model.safetensors'])\""))
if modal.is_local():
    image = image.add_local_file(HERE / "phase_b_spec.py", "/root/phase_b_spec.py")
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

    def padded_mean_z(self, tokens, layers):
        """The authors' mean: every position of the padded batch counts."""
        total = {L: 0.0 for L in layers}
        for k in range(0, len(tokens), AUTHORS_BATCH):
            _, cache = self.model.run_with_cache(tokens[k:k + AUTHORS_BATCH], names_filter=lambda n: n.endswith("attn.hook_z"))
            for L in layers:
                total[L] = total[L] + cache[f"blocks.{L}.attn.hook_z"].sum(dim=(0, 1))
        return {L: z / tokens.numel() for L, z in total.items()}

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


def hf_values(sweep):
    """Per-prompt output of the unmodified Hugging Face model at the last real token."""
    import numpy as np
    import torch
    from transformers import GPT2LMHeadModel
    hf = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION).cuda().eval()
    ref = np.zeros(len(sweep.io))
    for idx, t in sweep.groups:
        last = hf(t).logits[:, -1]
        r = torch.arange(len(idx), device=last.device)
        ref[idx] = (last[r, sweep.io[idx]] - last[r, sweep.s[idx]]).double().cpu().numpy()
    return ref


def hf_mean(sweep):
    return float(hf_values(sweep).mean())


def checks(model, prompts, sweep, cs, author_values):
    """Interface checks (design §8): HF model, padding, and agreement of the two evaluators where both are defined."""
    import numpy as np
    ref = hf_values(sweep)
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


@app.function(gpu="A10G", timeout=ARM_TIMEOUT_S, max_containers=1)
def sweep_arm(arm, expected, limit=None):
    assert version() == expected, (version(), expected)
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
    configs = range(CONFIGS) if limit is None else [*range(0, CONFIGS, CONFIGS // limit)][:-1] + [CONFIGS - 1]
    layers = {L for L, _ in heads}
    if source == "authors":
        rows = author_values(prompts, configs)
    else:
        fill = {"mean": lambda: ours.mean_z(layers), "padded_mean": lambda: ours.padded_mean_z(cs.tokenize_all(model, prompts)[0], layers),
                "zero": lambda: {L: torch.zeros(12, 64, device="cuda") for L in layers}}[ablation]()
        rows = (ours.values(c, heads, fill) for c in configs)
    t0 = time.time()
    table = np.array(list(rows), dtype=np.float64)
    if source == "authors":                                 # unmodified model, read where the authors read
        tokens, io_, s_ = cs.tokenize_all(model, prompts)
        last, r = model(tokens)[:, -1], torch.arange(len(prompts), device="cuda")
        info["reference_mean"] = float((last[r, io_] - last[r, s_]).double().mean())
    else:                                                   # Hugging Face model, last real token
        info["reference_mean"] = hf_mean(ours)
    info.update(version=version(), authors_commit=AUTHORS_COMMIT, gpt2_revision=GPT2_REVISION,
                intact_error=abs(float(table[-1].mean()) - info["reference_mean"]), arm=arm, configs=len(table), seconds=time.time() - t0, finite=bool(np.isfinite(table).all()),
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
    todo = []
    for arm in ARMS:
        if not approved or not (out / f"{arm}.npz").exists():
            todo.append(arm)
        elif bad := table_problems(out, arm, commit):
            sys.exit("existing table refused, move it away first: " + "; ".join(bad))
    # billed time of tables made by an earlier, interrupted launch also counts
    spent = sum(json.loads((out / f"{a}.json").read_text())["billed_s"] for a in ARMS if approved and a not in todo)
    infos = []
    for arm in todo:                                        # one at a time: the next arm starts only if its worst case fits
        if spent + ARM_TIMEOUT_S > GPU_LIMIT_H * 3600:
            sys.exit(f"STOP before {arm}: {spent / 3600:.2f} GPU-h used, {ARM_TIMEOUT_S / 3600:.1f} h could exceed the limit of {GPU_LIMIT_H} h")
        t0 = time.time()
        info, data = sweep_arm.remote(arm, version(), None if approved else 64)
        billed = time.time() - t0                           # includes start-up and queueing: an upper bound
        spent += billed
        info.update(commit=commit, dirty=dirty, billed_s=billed, sha256=hashlib.sha256(data).hexdigest())
        infos.append(info)
        print(json.dumps(info), flush=True)
        if approved:
            (out / f"{arm}.npz").write_bytes(data)
            (out / f"{arm}.json").write_text(json.dumps(info, indent=1))
            if bad := table_problems(out, arm, commit):
                sys.exit("ABORT: " + "; ".join(bad))
    print(f"GPU time: {spent / 3600:.2f} h")
    if not approved:
        hours = sum(i["seconds"] / i["configs"] for i in infos) * CONFIGS / 3600
        print(f"projected GPU time of the {len(ARMS)} sweeps: {hours:.2f} h (limit {GPU_LIMIT_H} h)")
        (HERE / "results" / "pilot_b.json").write_text(json.dumps(dict(arms=infos, projected_gpu_hours=hours), indent=1))
