import argparse
import time
from datetime import datetime, timezone
from functools import partial
import hashlib
import inspect
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu import matmul as official

from kernel import K, R, N, LENGTHS, fixed_plan, fused_xuv_native


WARMUP, REPEATS = 5, 64
OPTIONS = dict(xla_tpu_scoped_vmem_limit_kib=98304)


def _mm_reference(a,b):
    with jax.default_matmul_precision("highest"):
        return (a.astype(jnp.float32) @ b.astype(jnp.float32)).astype(a.dtype)


def _errors(actual, expected):
    a,b = np.asarray(actual,np.float32),np.asarray(expected,np.float32)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError("non-finite output/reference")
    return dict(relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12)),
                max_abs_error=float(np.max(np.abs(a-b))))


def _measure(compiled, jobs, warmup, repeats, seed):
    for name,(_,inputs) in jobs.items():
        for _ in range(warmup):
            jax.block_until_ready(compiled[name](*inputs))
    samples = {name:[] for name in jobs}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        # Rotate order to avoid systematically favoring the last implementation.
        for name in rng.permutation(list(jobs)):
            start = time.perf_counter_ns()
            result = compiled[name](*jobs[name][1])
            jax.block_until_ready(result)
            samples[name].append((time.perf_counter_ns()-start)/1e6)
            del result
    return {name:dict(latency_ms_avg=float(np.mean(ds)),latency_ms_p50=float(np.median(ds)),
                      latency_ms_p90=float(np.percentile(ds,90)),latency_ms_min=min(ds),
                      latency_ms_max=max(ds),iterations=len(ds),samples_ms=ds)
            for name,ds in samples.items()}


def sequential(x, u, v):
    mm = partial(official.matmul, block_shape=(1024, 1024), out_dtype=x.dtype)
    y = pltpu.with_memory_space_constraint(mm(x, u), pltpu.HBM)
    return mm(y, v)


def run_point(m, w, u, v):
    x = jax.random.normal(jax.random.fold_in(jax.random.key(42), m), (m, K)).astype(jnp.bfloat16)
    jax.block_until_ready(x)
    dense_tile = (min(2048, m), 2048, 512)
    dense = partial(official.matmul, block_shape=dense_tile[:2], block_k=dense_tile[2], out_dtype=x.dtype)
    fused_config = fixed_plan(m)
    jobs = dict(xw=(dense, (x,w)), xuv=(sequential, (x,u,v)), fused=(fused_xuv_native, (x,u,v)))
    rows = np.unique(np.r_[np.linspace(0, m-1, 32, dtype=np.int32), 255, 256, 511, 512, 1023])
    dense_ref = _mm_reference(x[rows], w)
    factor_ref = _mm_reference(_mm_reference(x[rows], u), v)
    exes, checks, call_counts = {}, {}, {}
    for name, (fn, args) in jobs.items():
        exe = jax.jit(fn).lower(*args).compile(compiler_options=OPTIONS)
        hlo = exe.as_text()
        call_counts[name] = sum("custom-call(" in line and 'custom_call_target="tpu_custom_call"' in line
                                for line in hlo.splitlines())
        assert call_counts[name] == (2 if name == "xuv" else 1)
        out = jax.block_until_ready(exe(*args))
        assert out.shape == (m, N) and out.dtype == jnp.bfloat16
        checks[name] = _errors(out[rows], dense_ref if name == "xw" else factor_ref)
        assert checks[name]["relative_l2"] < .002
        exes[name] = exe
        del out
    order_seed = 13000 + m
    times = _measure(exes, jobs, WARMUP, REPEATS, order_seed)
    print(f"M={m}", {n:round(row["latency_ms_avg"],5) for n,row in times.items()}, flush=True)
    return dict(M=m, order_seed=order_seed, xw_tile=dense_tile, xu_tile=[1024,1024,256],
                yv_tile=[1024,1024,256], fused=fused_config, sampled_rows=rows.tolist(),
                checks=checks, custom_calls=call_counts, timings=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("timing-new.json"))
    args = parser.parse_args()
    device, = jax.devices()
    assert device.platform == "tpu" and "v5 lite" in device.device_kind.lower()
    assert inspect.signature(official.matmul).parameters["block_k"].default == 256
    dest = args.output
    if dest.exists():
        raise FileExistsError(dest)
    key_u, key_v = jax.random.split(jax.random.key(42))
    u = (jax.random.normal(key_u,(K,R)) / math.sqrt(K)).astype(jnp.bfloat16)
    v = (jax.random.normal(key_v,(R,N)) / math.sqrt(R)).astype(jnp.bfloat16)
    w = jax.block_until_ready(_mm_reference(u,v))
    report = dict(device=device.device_kind, jax=jax.__version__, K=K, R=R, N=N,
                  lengths=LENGTHS, dtype="BF16", accumulation="FP32", output="M,N",
                  weights="Synthetic U and V, W=BF16(U@V) materialized outside timing.", seed=42,
                  compiler_options=OPTIONS, warmup=WARMUP, repeats=REPEATS, profiler=False,
                  sources={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                           for p in (__file__, Path(__file__).with_name("kernel.py"),
                                     official.__file__)}, cases=[])
    for m in LENGTHS:
        report["cases"].append(run_point(m,w,u,v))
        report["utc"]=datetime.now(timezone.utc).isoformat()
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)


if __name__ == "__main__":
    main()
