"""Fixed fused XUV schedule used for the Figure 4 timings."""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
K, R, N = 8192, 4096, 16384
SCHEDULE = dict(
    token_block=1024,
    input_block=2048,
    rank_block=1024,
    yv_rank_block=4096,
    output_block=2048,
    reduction_subtile=None,
    input_cache_rows=2048,
    x_cache_policy='stream',
    x_slots=2,
    u_slots=2,
    v_slots=2,
    out_slots=2,
    scoped_vmem_limit_bytes=92274688,
    estimated_vmem_bytes=71303168,
    yv_inner_rows=256,
    direct_output=True,
)


def fixed_plan(m):
    if m not in LENGTHS:
        raise ValueError(f"Unsupported sequence length {m}")
    return dict(SCHEDULE, padded_shape=dict(S=m, K=K, R=R, N=N))


def _pad(a, rows, cols):
    return jnp.pad(a, ((0, rows - a.shape[0]), (0, cols - a.shape[1])))


def fused_xuv_native(X, U, V):
    """X[S,K] @ U[K,R] @ V[R,N] -> O[S,N]; one Pallas call, one XU strip in VMEM.

    Like the JAX TPU FlashAttention forward pass, the first grid axis selects
    independent token strips. The last grid axis advances in order and the
    index maps keep unchanged windows in place across consecutive steps.
    """
    if any(a.dtype != jnp.bfloat16 for a in (X, U, V)):
        raise TypeError("Figure 4 uses BF16 inputs")
    s, k = X.shape
    r, n = V.shape
    if (k, r, n) != (K, R, N) or U.shape != (K, R):
        raise ValueError("Expected Figure 4 dimensions K=8192, R=4096, N=16384")
    dtype = X.dtype
    plan = fixed_plan(s)
    bm, bk, br, bn = (plan[key] for key in ("token_block", "input_block", "rank_block", "output_block"))
    sp, kp, rp, npad = (plan["padded_shape"][axis] for axis in ("S", "K", "R", "N"))
    cached_k = plan["input_cache_rows"]
    nk, nr, nn = kp // bk, rp // br, npad // bn
    yv_br = plan["yv_rank_block"]
    yv_steps = rp // yv_br
    xu_steps = nr * nk
    dot_dtype = jnp.bfloat16
    precision = lax.Precision.DEFAULT

    # While one stage runs, hold the other factor's index at its adjacent
    # boundary tile. O's index changes only after an entire R reduction.
    def u_window(strip, step):
        del strip
        pos = jnp.minimum(step, xu_steps - 1)
        return pos % nk, pos // nk

    def v_window(strip, step):
        del strip
        pos = jnp.maximum(step - xu_steps, 0)
        return pos % yv_steps, pos // yv_steps

    def x_window(strip, step):
        return strip, u_window(strip, step)[0]

    def o_window(strip, step):
        return strip, v_window(strip, step)[1]

    def kernel(x_ref, u_ref, v_ref, out_ref, y_strip, acc):
        step = pl.program_id(1)

        def initialize(red, width):
            @pl.when(red == 0)
            def clear():
                acc[:, :width] = jnp.zeros((bm, width), jnp.float32)

        def update(lhs, rhs, width):
            acc[:, :width] += jnp.dot(lhs.astype(dot_dtype), rhs.astype(dot_dtype),
                                      preferred_element_type=jnp.float32, precision=precision)

        @pl.when(step < xu_steps)
        @jax.named_scope("XU_MXU")
        def xu_stage():
            r_block, k_block = step // nk, step % nk
            initialize(k_block, br)
            update(x_ref[...], u_ref[...], br)

            @pl.when(k_block == nk - 1)
            def keep_y():
                y_strip[:, pl.ds(r_block * br, br)] = acc[:, :br].astype(dtype)

        @pl.when(step >= xu_steps)
        @jax.named_scope("YV_MXU")
        def yv_stage():
            @pl.loop(0, bm, step=256, unroll=False)
            def yv_rows(row):
                rows = pl.ds(row, 256)
                out_ref[rows, :] = jnp.dot(
                    y_strip[rows, :].astype(dot_dtype), v_ref[...].astype(dot_dtype),
                    preferred_element_type=jnp.float32, precision=precision).astype(dtype)

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0, grid=(sp // bm, xu_steps + nn * yv_steps),
        in_specs=(pl.BlockSpec((bm, cached_k), x_window, pipeline_mode=pl.Buffered(plan["x_slots"])),
                  pl.BlockSpec((bk, br), u_window, pipeline_mode=pl.Buffered(plan["u_slots"])),
                  pl.BlockSpec((yv_br, bn), v_window, pipeline_mode=pl.Buffered(plan["v_slots"]))),
        out_specs=pl.BlockSpec((bm, bn), o_window, pipeline_mode=pl.Buffered(plan["out_slots"])),
        scratch_shapes=(pltpu.VMEM((bm, rp), dtype), pltpu.VMEM((bm, br), jnp.float32)))
    call = pl.pallas_call(kernel, name="fused_xuv_native_v5e", interpret=False,
                          grid_spec=grid, out_shape=jax.ShapeDtypeStruct((sp, npad), dtype),
                          compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                                               vmem_limit_bytes=plan["scoped_vmem_limit_bytes"]))
    return call(_pad(X, sp, kp), _pad(U, kp, rp), _pad(V, rp, npad))[:s, :n]
