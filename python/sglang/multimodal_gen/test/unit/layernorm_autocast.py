"""Eager FP32LayerNorm diagnostic. Run with python check_layernorm_autocast.py.

Each case uses identical low-precision activations and optional FP32 affine
parameters for all four calls. AMP dtype matches the activation dtype.
direct_off is the current SGLang NPU path. direct_on removes the autocast
guard under ambient AMP. cast_* explicitly promote x and restore its dtype.
Compare raw output dtypes separately from values rounded to the input dtype.
Only CPU metrics and the FP64 reference are chunked. CSV contains all pairs.
"""

import argparse
import csv
import math
from collections import defaultdict
from importlib.metadata import version

import torch
import torch.nn.functional as F

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
DATA = {
    "random": (1.0, 0.0),
    "tiny": (0.001, 0.0),
    "offset": (0.5, 128.0),
    "constant": (0.0, 1.0),
}
PAIRS = [
    ("direct_off", "cast_off"),
    ("direct_on", "direct_off"),
    ("direct_on", "cast_on"),
    ("cast_on", "cast_off"),
]


def run_paths(x, w, b, eps):
    outputs, raw = {}, {}
    for amp in (False, True):
        with torch.autocast(x.device.type, dtype=x.dtype, enabled=amp):
            if torch.is_autocast_enabled(x.device.type) != amp:
                raise RuntimeError(
                    f"Requested autocast={amp} unavailable for {x.dtype}"
                )
            for promote in (False, True):
                name = ("cast" if promote else "direct") + ("_on" if amp else "_off")
                y = F.layer_norm(x.float() if promote else x, (x.size(-1),), w, b, eps)
                raw[name] = str(y.dtype).removeprefix("torch.")
                outputs[name] = y.to(x.dtype)
    return outputs, raw


def ordered(y):
    # Map both signed zeros to zero and keep adjacent finite values one apart.
    bits = y.view(torch.int16).int()
    return torch.where(bits < 0, -32768 - bits, bits)


def compare(x, w, b, eps, outputs, raw):
    wc, bc = (None if p is None else p.cpu().double() for p in (w, b))
    errors = defaultdict(float)
    misses = defaultdict(int)
    stats = {
        pair: {
            "changed": 0,
            "changed_rows": 0,
            "max_abs": 0.0,
            "max_ulp": 0,
            "gt1ulp": 0,
            "squared": 0.0,
        }
        for pair in PAIRS
    }
    for start in range(0, len(x), max(1, 524288 // x.size(-1))):
        sl = slice(start, start + max(1, 524288 // x.size(-1)))
        ref = F.layer_norm(x[sl].cpu().double(), (x.size(-1),), wc, bc, eps)
        rounded = ref.to(x.dtype)
        ys = {k: v[sl].cpu() for k, v in outputs.items()}
        for name, y in ys.items():
            if not y.isfinite().all():
                raise ValueError(
                    f"{name} nonfinite outputs in chunk starting at row {start}"
                )
            errors[name] += (y.double() - ref).square().sum().item()
            misses[name] += (y != rounded).sum().item()
        for (a, bname), st in stats.items():
            u, v = ys[a], ys[bname]
            if torch.equal(u, v):
                continue
            mask = u != v
            st["changed"] += mask.sum().item()
            st["changed_rows"] += mask.any(-1).sum().item()
            u, v = u[mask], v[mask]
            ulp = (ordered(u) - ordered(v)).abs()
            delta = u.double() - v.double()
            st["max_abs"] = max(st["max_abs"], delta.abs().max().item())
            st["max_ulp"] = max(st["max_ulp"], ulp.max().item())
            st["gt1ulp"] += (ulp > 1).sum().item()
            st["squared"] += delta.square().sum().item()
    n = x.numel()
    for (a, bname), st in stats.items():
        rmse = math.sqrt(st.pop("squared") / n)
        yield dict(
            pair=f"{a}/{bname}",
            raw_a=raw[a],
            raw_b=raw[bname],
            elements=n,
            **st,
            percent=100 * st["changed"] / n,
            rmse=rmse,
            fp64_rmse_a=math.sqrt(errors[a] / n),
            fp64_rmse_b=math.sqrt(errors[bname] / n),
            rounded_ref_misses_a=misses[a],
            rounded_ref_misses_b=misses[bname],
        )


def make_input(m, n, data, dtype, device, seed):
    scale, offset = DATA[data]
    rng = torch.Generator().manual_seed(seed)
    x = torch.empty((m, n), dtype=dtype, device=device)
    for block in x.split(256):
        z = torch.randn(256, n, generator=rng)
        block.copy_(z[: len(block)].mul_(scale).add_(offset).to(dtype))
    return x


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=list(DTYPES))
    parser.add_argument("--rows", type=int, nargs="+", default=[64])
    parser.add_argument(
        "--widths",
        type=int,
        nargs="+",
        default=[24, 63, 64, 1024, 1536, 3072, 4096, 5120, 8192],
    )
    parser.add_argument("--data", choices=DATA, nargs="+", default=list(DATA))
    parser.add_argument("--eps", type=float, nargs="+", default=[1e-6, 1e-5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="layernorm_autocast.csv")
    parser.add_argument(
        "--verbose", action="store_true", help="Print all changed pairs"
    )
    args = parser.parse_args()
    if min(args.widths + args.rows) <= 0 or min(args.eps) <= 0:
        parser.error("rows, widths and eps must be positive")
    print(torch.__version__, args)
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401 - register NPU backend

        print(
            "torch_npu",
            version("torch-npu"),
            torch.npu.get_device_name(torch.device(args.device).index or 0),
        )
    totals = defaultdict(list)
    with open(args.csv, "w", newline="") as file:
        writer = None
        for dt in args.dtypes:
            for n in args.widths:
                rng = torch.Generator().manual_seed(args.seed + 1)
                w, b = [torch.randn(n, generator=rng).to(args.device) for _ in range(2)]
                for m in args.rows:
                    for data in args.data:
                        x = make_input(m, n, data, DTYPES[dt], args.device, args.seed)
                        for affine in (False, True):
                            params = (w, b) if affine else (None, None)
                            for eps in args.eps:
                                case = {
                                    "dtype": dt,
                                    "rows": m,
                                    "width": n,
                                    "data": data,
                                    "affine": affine,
                                    "eps": eps,
                                }
                                try:
                                    out, raw = run_paths(x, *params, eps)
                                    for result in compare(x, *params, eps, out, raw):
                                        row = {**case, **result}
                                        if writer is None:
                                            writer = csv.DictWriter(
                                                file, fieldnames=list(row)
                                            )
                                            writer.writeheader()
                                        writer.writerow(row)
                                        totals[dt, result["pair"]].append(result)
                                        if args.verbose and result["changed"]:
                                            print(case, result, flush=True)
                                    del out
                                except (RuntimeError, ValueError) as exc:
                                    raise RuntimeError(f"{case}: {exc}") from exc
                        file.flush()
                        del x
    print(
        "Raw LayerNorm dtypes before restoring input dtype. Values compared after restoration."
    )
    for (dt, pair), records in totals.items():
        count = sum(r["changed"] for r in records)
        size = sum(r["elements"] for r in records)
        changed = sum(r["changed"] > 0 for r in records)
        types = sorted({r["raw_a"] + "/" + r["raw_b"] for r in records})

        def pooled_rmse(key, records=records, size=size):
            return math.sqrt(sum(r[key] ** 2 * r["elements"] for r in records) / size)

        print(
            f"{dt} {pair} raw={','.join(types)} cases={changed}/{len(records)} "
            f"diff={count}/{size} ({100 * count / size:.6g}%) "
            f"max_abs={max(r['max_abs'] for r in records):.6g} "
            f"max_ulp={max(r['max_ulp'] for r in records)} "
            f"gt1ulp={sum(r['gt1ulp'] for r in records)} "
            f"fp64_rmse={pooled_rmse('fp64_rmse_a'):.9g}/{pooled_rmse('fp64_rmse_b'):.9g} "
            f"worst_case_rmse={max(r['rmse'] for r in records):.6g}"
        )
    print("CSV:", args.csv)


if __name__ == "__main__":
    main()
