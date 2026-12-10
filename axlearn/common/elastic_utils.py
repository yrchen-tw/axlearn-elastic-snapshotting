# Copyright © 2025 Apple Inc.
"""Elastic training utilities for the Pathways backend (no-ops on McJAX)."""
# pylint: disable=protected-access

import contextlib
import math
from collections.abc import Iterator, Mapping
from typing import Any, Optional

import jax
import numpy as np
from absl import flags, logging
from pathwaysutils.elastic import elastic, manager

from axlearn.common import config, gradient_accumulation, input_dispatch, measurement, utils

elastic_manager: Optional[manager.Manager] = None


def get_manager() -> Any:
    if elastic_manager is not None:
        return elastic_manager
    return getattr(manager, "get_default_manager", lambda: None)()


def elastic_enabled() -> bool:
    return get_manager() is not None


def available_slice_count() -> Optional[int]:
    """Returns the number of healthy slices, or None when not elastic or if the check fails."""
    mgr = get_manager()
    if mgr is None:
        return None
    try:
        return len(elastic.get_active_slice_indices(slice_to_devices=mgr.slice_to_devices))
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning("Failed to check the available slices: %s", e)
        return None


def configure_trainer(cfg: Any, fv: flags.FlagValues) -> None:
    cfg.elastic_enabled, cfg.elastic_min_slice_count = True, fv.elastic_min_slice_count
    cfg.elastic_init_min_slice_count = getattr(fv, "elastic_init_min_slice_count", -1)
    cfg.elastic_init_timeout_secs = getattr(fv, "elastic_init_timeout_secs", 180)
    cfg.elastic_scale_grad_accumulation = fv.elastic_scale_grad_accumulation
    cfg.elastic_max_batch_multiplier = getattr(fv, "elastic_max_batch_multiplier", 1)
    cfg.checkpointer.skip_uncommitted_checkpoint = False
    if fv.elastic_backup_kind == "snapshot":
        from orbax.checkpoint.experimental.v1.training.pathways import Snapshotter

        dims = getattr(cfg.mesh_shape, "dcn_mesh_shape", cfg.mesh_shape)
        ax = dims.index(-1) if -1 in dims else next((i for i, d in enumerate(dims) if d != 1), 0)
        snap = config.config_for_class(Snapshotter).set(replica_axis_index=ax)
        snap.copy_device_arrays_for_async_transfer = fv.elastic_snapshot_stage_in_hbm
        cfg.checkpointer.set(replica_axis_index=ax, snapshotter=snap)
        cfg.checkpointer.snapshot_every_n_steps = fv.elastic_snapshot_every_n_steps


def create_manager(cfg: Any, *, poll_interval: float | int = 5) -> Optional[manager.Manager]:
    """Creates the Pathways elastic manager, preferring full slices at startup."""
    if not cfg.elastic_enabled:
        return None
    init_min = cfg.elastic_init_min_slice_count
    run_min = cfg.elastic_min_slice_count
    timeout = cfg.elastic_init_timeout_secs
    can_fallback = (
        timeout is not None
        and timeout > 0
        and run_min > 0
        and (init_min < 1 or init_min > run_min)
    )
    try:
        return manager.Manager(
            minimum_slice_count=init_min,
            poll_interval=poll_interval,
            timeout=timeout if can_fallback else None,
        )
    except TimeoutError:
        logging.warning(
            "[ELASTIC] Timed out after %ss waiting for init_min_slice_count=%s; "
            "falling back to elastic_min_slice_count=%s.",
            timeout,
            init_min,
            run_min,
        )
        return manager.Manager(minimum_slice_count=run_min, poll_interval=poll_interval)


def is_degraded(trainer: Any) -> bool:
    """Returns True when elastic training is currently running on fewer than all slices."""
    mgr = getattr(trainer, "_elastic_manager", None)
    return mgr is not None and mgr.active_slice_count < mgr.total_slice_count


def full_mesh(trainer: Any) -> Any:
    """Returns a full-slice Mesh context for unchunked evaler init when starting degraded."""
    mgr, cfg = trainer._elastic_manager, trainer._config
    if mgr is None or mgr.active_slice_count >= mgr.total_slice_count:
        return contextlib.nullcontext()
    all_devs = [d for i in sorted(mgr.slice_to_devices) for d in mgr.slice_to_devices[i]]
    devs = utils.create_device_mesh(cfg.mesh_shape, devices=all_devs)
    return jax.sharding.Mesh(devs, cfg.mesh_axis_names)


@contextlib.contextmanager
def eval_input_mesh(trainer: Any, evaler_cfg: Any) -> Iterator[bool]:
    """Enters a 1-slice mesh for chunkable evalers, or `full_mesh()` as fallback.

    Yields True if the evaler's `SpmdInputDispatcher` was chunked to per-slice batches
    (enabling eval on degraded slice counts via `eval_batches`), else False.
    """
    mgr, cfg = trainer._elastic_manager, trainer._config
    if mgr is None:
        yield False
        return
    input_cfg = evaler_cfg.input
    disp = getattr(input_cfg, "input_dispatcher", None)
    total = mgr.total_slice_count
    if (
        jax.process_count() == 1
        and isinstance(disp, input_dispatch.SpmdInputDispatcher.Config)
        and total > 0
        and disp.global_logical_batch_size % total == 0
    ):
        per_slice_batch = disp.global_logical_batch_size // total
        devs = utils.create_device_mesh(cfg.mesh_shape, devices=mgr.slice_to_devices[0])
        one_slice_mesh = jax.sharding.Mesh(devs, cfg.mesh_axis_names)
        spec = (
            disp.partition_spec
            if isinstance(getattr(disp, "partition_spec", None), jax.sharding.PartitionSpec)
            else getattr(input_cfg, "partition_spec", None)
        )
        with one_slice_mesh:
            if not isinstance(spec, jax.sharding.PartitionSpec):
                spec = utils.input_partition_spec()
            per_slice_partitions = math.prod(
                one_slice_mesh.shape[axis] for axis in jax.tree.leaves(spec[0])
            )
            if (
                per_slice_batch >= per_slice_partitions
                and per_slice_batch % per_slice_partitions == 0
            ):
                disp.global_logical_batch_size = per_slice_batch
                yield True
                return
    with full_mesh(trainer):
        yield False


def _is_signed_int(x: Any) -> bool:
    return np.issubdtype(np.dtype(x.dtype), np.signedinteger)


def _is_maskable(batch_or_spec: Any) -> bool:
    """Whether eval examples with this structure can be masked out of eval metrics.

    Follows the causal LM convention (`causal_lm._infer_live_targets`): an example contributes
    nothing to target-based metrics if `live_targets` is 0 or, absent `live_targets`, if
    `target_labels` < 0.
    """
    if not isinstance(batch_or_spec, Mapping):
        return False
    if "live_targets" in batch_or_spec:
        return True
    labels = batch_or_spec.get("target_labels")
    return labels is not None and _is_signed_int(labels)


def _mask_eval_chunk(chunk: Any) -> Optional[dict]:
    """Returns a copy of `chunk` whose examples are excluded from eval metrics, or None."""
    if not _is_maskable(chunk):
        return None
    masked = dict(chunk)
    if "live_targets" in masked:
        masked["live_targets"] = np.zeros_like(masked["live_targets"])
    if "target_labels" in masked and _is_signed_int(masked["target_labels"]):
        masked["target_labels"] = np.full_like(masked["target_labels"], -1)
    return masked


def _eval_inputs_maskable(evaler: Any) -> bool:
    """Whether `evaler`'s input examples can be masked (see `_is_maskable`).

    Uses `evaler.input.element_spec()`, which builds the eval dataset.
    """
    try:
        return _is_maskable(evaler.input.element_spec())
    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.warning("[ELASTIC] Cannot inspect eval element_spec of %s: %s", evaler, e)
        return False


_UNSET = object()


def eval_mask_unsafe_reason(evaler: Any) -> Optional[str]:
    """Returns why masked fill examples could leak into `evaler`'s results, or None (cached).

    Masked fill (see `eval_batches`) is exact only if every consumer of the eval examples ignores
    examples with `live_targets=0` / `target_labels=-1`, so it requires all of:
    1. the metric calculator opts in via `BaseMetricCalculator.elastic_masked_fill_safe()`
       (by default only a plain `ModelSummaryAccumulator` calling `model.forward`);
    2. no `output_writer`, which would write the fill examples;
    3. eval inputs with `live_targets` or signed `target_labels` (see `_is_maskable`).

    It is only called when masking is actually required, i.e. while degraded to a slice count
    that does not divide the total slice count, since (3) builds the eval dataset once.
    """
    reason = getattr(evaler, "_elastic_mask_unsafe_reason", _UNSET)
    if reason is not _UNSET:
        return reason
    calc = getattr(evaler, "metric_calculator", None)
    opt_in = getattr(calc, "elastic_masked_fill_safe", None)
    if not (callable(opt_in) and opt_in()):
        reason = (
            f"metric_calculator {type(calc).__name__} does not opt in to masked fill examples "
            "(elastic_masked_fill_safe)"
        )
    elif "output_writer" in getattr(evaler, "children", {}):
        reason = "its output_writer would write the masked fill examples"
    elif not _eval_inputs_maskable(evaler):
        reason = "eval inputs have no 'live_targets' or signed 'target_labels' to mask"
    else:
        reason = None
    evaler._elastic_mask_unsafe_reason = reason
    return reason


def eval_skip_reason(trainer: Any, evaler: Any) -> Optional[str]:
    """Returns why `evaler` cannot run exactly on the current (degraded) mesh, or None.

    The active slice count is derived from the trainer's current mesh, i.e. the mesh that
    `SpmdEvaler.eval_step` (and `eval_batches`) will actually run on.
    """
    mgr = trainer._elastic_manager
    if mgr is None:
        return None
    total = mgr.total_slice_count
    active = trainer._mesh.size // len(mgr.slice_to_devices[0])
    if active >= total:
        return None
    if not getattr(evaler, "_elastic_chunked_input", False):
        return (
            f"unchunked evaler cannot run on {active}/{total} slices; "
            "it resumes once all slices are back"
        )
    if total % active != 0 and (unsafe := eval_mask_unsafe_reason(evaler)):
        return (
            f"masked fill padding needed on {active}/{total} slices is unsafe: {unsafe}; "
            f"it runs whenever the active slice count divides {total}"
        )
    return None


def eval_due(evaler: Any, *, step: int, train_summaries: Optional[Any]) -> bool:
    """Whether `evaler`'s eval policy wants to run at `step`.

    Only called for evals that are skipped, i.e. when `SpmdEvaler.eval_step` (which otherwise
    queries the policy) is not called, so stateful policies are still queried once per step.
    """
    return bool(evaler._eval_policy(step=step, train_summaries=train_summaries or {}))


def eval_fallback_mesh(trainer: Any, evaler: Any) -> Optional[jax.sharding.Mesh]:
    """Returns a sub-mesh of the active slices on which a skipped chunked evaler runs exactly.

    The sub-mesh spans the largest number of active slices that divides `total_slice_count`, so
    `eval_batches` needs no masked fill. Returns None for unchunked evalers (which need all
    slices) or if no smaller slice count helps.
    """
    mgr = trainer._elastic_manager
    if mgr is None or not getattr(evaler, "_elastic_chunked_input", False):
        return None
    mesh_ids = {d.id for d in trainer._mesh.devices.flat}
    active = [
        i
        for i in sorted(mgr.slice_to_devices)
        if all(d.id in mesh_ids for d in mgr.slice_to_devices[i])
    ]
    total = mgr.total_slice_count
    n = max((c for c in range(1, len(active) + 1) if total % c == 0), default=0)
    if n == 0 or n == len(active):
        return None
    cfg = trainer._config
    devs = [d for i in active[:n] for d in mgr.slice_to_devices[i]]
    return jax.sharding.Mesh(
        utils.create_device_mesh(cfg.mesh_shape, devices=devs), cfg.mesh_axis_names
    )


def _move_to_mesh(tree: Any, mesh: jax.sharding.Mesh) -> Any:
    """Copies `tree` onto `mesh`, keeping each array's partition spec."""

    def _move(x: Any) -> Any:
        sharding = getattr(x, "sharding", None)
        if sharding is None:
            return x
        spec = (
            sharding.spec
            if isinstance(sharding, jax.sharding.NamedSharding)
            else jax.sharding.PartitionSpec()
        )
        return jax.device_put(x, jax.sharding.NamedSharding(mesh, spec))

    return jax.tree.map(_move, tree)


def run_eval_on_mesh(
    trainer: Any,
    evaler: Any,
    mesh: jax.sharding.Mesh,
    *,
    prng_key: Any,
    model_params: Any,
    train_summaries: Optional[Any],
) -> tuple[Any, Any]:
    """Force-runs `evaler` on `mesh`, a subset of the trainer mesh.

    Model params and the PRNG key are copied onto `mesh` (params usually already reside on those
    devices, replicated across slices, but this temporarily holds a second copy in HBM), and the
    returned PRNG key is copied back onto the trainer mesh.

    Returns:
        (prng_key, summaries).
    """
    with mesh:
        prng_key, summaries, _ = evaler.eval_step(
            trainer.step,
            prng_key=_move_to_mesh(prng_key, mesh),
            model_params=_move_to_mesh(model_params, mesh),
            train_summaries=train_summaries,
            force_run=True,
        )
    return _move_to_mesh(prng_key, trainer._mesh), summaries


def handle_skipped_eval(
    trainer: Any,
    evaler_name: str,
    evaler: Any,
    *,
    skip_reason: str,
    prng_key: Any,
    force_run: bool,
    train_summaries: Optional[Any],
) -> tuple[Any, Any]:
    """Handles an evaler that `eval_skip_reason` says cannot run on the current mesh.

    If the eval was due (forced or by policy), it is recorded in `trainer._pending_evals` and
    `SpmdTrainer._run_eval` runs it as soon as the evaler can run again, and an
    `elastic_eval_skipped` summary is written. At `max_step`, where no later step can run it,
    chunked evalers instead run right away on `eval_fallback_mesh` (exact, without masked fill);
    unchunked evalers, which need all slices, are dropped with an error.

    Returns:
        (prng_key, summaries), where summaries is None unless the eval ran on a fallback mesh.
    """
    step = trainer.step
    if force_run or eval_due(evaler, step=step, train_summaries=train_summaries):
        trainer._pending_evals.setdefault(evaler_name, step)
        evaler.summary_writer(step, {"elastic_eval_skipped": 1.0})
    if evaler_name not in trainer._pending_evals or step < trainer._config.max_step:
        return prng_key, None
    skipped_at = trainer._pending_evals[evaler_name]
    mesh = eval_fallback_mesh(trainer, evaler)
    if mesh is None:
        logging.error(
            "[ELASTIC] Dropping final eval of %s at max_step %s (pending since step %s): %s.",
            evaler_name,
            step,
            skipped_at,
            skip_reason,
        )
        return prng_key, None
    per_slice = len(trainer._elastic_manager.slice_to_devices[0])
    logging.warning(
        "[ELASTIC] Running final eval of %s at max_step %s (pending since step %s) on %d of %d "
        "active slices.",
        evaler_name,
        step,
        skipped_at,
        mesh.size // per_slice,
        trainer._mesh.size // per_slice,
    )
    prng_key, summaries = run_eval_on_mesh(
        trainer,
        evaler,
        mesh,
        prng_key=prng_key,
        model_params=trainer.model_params_for_eval(),
        train_summaries=train_summaries,
    )
    del trainer._pending_evals[evaler_name]
    return prng_key, summaries


def _eval_pad_chunk(evaler: Any, sample_chunk: Any) -> Any:
    """Builds a chunk of padding examples like the input pipeline's own eval padding."""
    batcher = getattr(getattr(evaler.input, "config", None), "batcher", None)
    pad_fn = getattr(batcher, "pad_example_fn", None)
    if pad_fn is None:
        logging.log_first_n(
            logging.WARNING,
            "[ELASTIC] Eval input of %s has no batcher.pad_example_fn; padding with zeros.",
            1,
            evaler,
        )
    else:
        pad_fn = config.maybe_instantiate(pad_fn)
        try:
            import tensorflow as tf  # pylint: disable=import-outside-toplevel

            elem_spec = jax.tree.map(
                lambda x: tf.TensorSpec(shape=x.shape[1:], dtype=tf.as_dtype(x.dtype)),
                sample_chunk,
            )
            pad_ex = jax.tree.map(np.asarray, pad_fn(elem_spec))
            return jax.tree.map(
                lambda ex, s: np.broadcast_to(ex[None, ...], s.shape),
                pad_ex,
                sample_chunk,
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning(
                "[ELASTIC] Falling back to zero eval padding after pad_example_fn failed: %s",
                e,
            )
    return jax.tree.map(np.zeros_like, sample_chunk)


def eval_batches(evaler: Any, batches: Any) -> Any:
    """Combines per-slice eval chunks into batches of `k` chunks for the active mesh.

    To keep eval metrics independent of the active slice count `k` (and identical to a
    non-elastic run with the original global batch), the chunk stream is:

    1. Padded to a multiple of `total_slice_count` chunks with the input's `pad_example_fn`.
       This reproduces exactly the padding the input pipeline applies with the original
       (full-slice) global batch size, including its effect on metrics.
    2. If `k` does not divide that count, the last batch is filled with *masked* chunks
       (`live_targets=0` / `target_labels=-1`), which contribute nothing to target-based
       metrics. Callers must not run evalers for which masking is unsafe in that case
       (see `eval_mask_unsafe_reason` and `eval_skip_reason`).
    """
    if not getattr(evaler, "_elastic_chunked_input", False):
        return batches
    mgr = getattr(getattr(evaler, "parent", None), "_elastic_manager", None) or get_manager()
    if mgr is None:
        return batches
    mesh = jax._src.mesh.thread_resources.env.physical_mesh
    if mesh.empty:
        return batches
    per_slice = len(mgr.slice_to_devices[0])
    k = max(1, mesh.size // per_slice)
    total = mgr.total_slice_count

    def _concat(chunks: list) -> Any:
        return jax.tree.map(lambda *a: np.concatenate(a, axis=0), *chunks)

    def _gen():
        buf, num_chunks, last = [], 0, None
        for last in batches:
            num_chunks += 1
            buf.append(last)
            if len(buf) == k:
                yield _concat(buf)
                buf = []
        if num_chunks == 0:
            return
        num_pads = -num_chunks % total
        pad = _eval_pad_chunk(evaler, last) if num_pads or buf else None
        for _ in range(num_pads):
            buf.append(pad)
            if len(buf) == k:
                yield _concat(buf)
                buf = []
        if buf:
            fill = _mask_eval_chunk(pad)
            unsafe = (
                "eval inputs have no 'live_targets' or signed 'target_labels'"
                if fill is None
                else eval_mask_unsafe_reason(evaler)
            )
            if unsafe:
                raise ValueError(
                    f"{k}/{total} active slices need masked fill padding for eval, "
                    f"which is unsafe: {unsafe}."
                )
            yield _concat(buf + [fill] * (k - len(buf)))

    return _gen()


def input_mesh(trainer: Any, input_cfg: Any) -> Any:
    mgr, cfg = trainer._elastic_manager, trainer._config
    if mgr is None or jax.process_count() != 1:
        return contextlib.nullcontext()
    if disp := getattr(input_cfg, "input_dispatcher", None):
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 1
        disp.global_logical_batch_size //= mgr.total_slice_count * s0
        trainer._chunked_input = True
    devs = utils.create_device_mesh(cfg.mesh_shape, devices=mgr.slice_to_devices[0])
    return jax.sharding.Mesh(devs, cfg.mesh_axis_names)


def next_batch(trainer: Any, it: Any, *, specs: Any = None) -> Any:
    k = getattr(trainer, "_elastic_chunks", 1)
    if specs is not None:
        return jax.tree.map(
            lambda x: jax.ShapeDtypeStruct((k * x.shape[0], *x.shape[1:]), x.dtype), specs
        )
    if k == 1:
        return next(it)
    return jax.tree.map(lambda *a: np.concatenate(a), *[next(it) for _ in range(k)])


def compiled_train_step_key(trainer: Any, devices: Any = None) -> tuple[Any, ...]:
    """Cache key for ``SpmdTrainer._compiled_train_steps``.

    Includes both the ordered device IDs and the active elastic step plan
    ``(batch_multiplier, minibatch_steps, chunks)`` so an executable cached
    under an earlier plan (for example GA ``batch=1x, steps=2`` compiled during
    degraded cold start before ``record_baseline_memory()`` raises
    ``max_batch``) is never reused when ``plan_step_scaling()`` later selects a
    different plan on the same device subset.
    """
    if devices is None:
        devices = trainer._mesh.devices
    return (
        tuple(d.id for d in devices.flat),
        getattr(trainer, "_elastic_step_plan", None),
    )


def reconfigure_mesh(trainer: Any, live: Any) -> tuple[int, int]:
    cfg, mgr = trainer._config, trainer._elastic_manager
    if not isinstance(live, np.ndarray):
        live = utils.create_device_mesh(cfg.mesh_shape, devices=live)
    trainer._mesh = jax.sharding.Mesh(live, cfg.mesh_axis_names)
    with trainer.mesh():
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 0
        sc = cfg.elastic_scale_grad_accumulation
        if mgr:
            plan_kw: dict[str, Any] = dict(num_devices=live.size, scale=sc)
            max_b = getattr(cfg, "elastic_max_batch_multiplier", 1)
            if max_b > 0:
                slices_for = getattr(mgr, "_slices_for", None)
                slices = slices_for(live.size) if callable(slices_for) else None
                mgr_cap = getattr(mgr, "_slice_batch_caps", {}).get(
                    slices, getattr(mgr, "_max_batch_multiplier", None)
                )
                plan_kw["max_batch_multiplier"] = min(max_b, mgr_cap) if mgr_cap else max_b
            b, n, c = mgr.plan_step_scaling(s0, **plan_kw)
        else:
            b, n, c = (1, s0, 1)
        trainer._elastic_chunks = c if getattr(trainer, "_chunked_input", False) else 1
        trainer._elastic_step_plan = (b, n, trainer._elastic_chunks)
        acc = gradient_accumulation.MetricAccumulator.default_config()
        xform = gradient_accumulation.with_minibatch_steps(steps=n, metric_accumulator=acc)
        trainer.learner._forward_fn_transformation = xform if n > 0 else lambda f: f
        specs = trainer._trainer_state_specs
        trainer._trainer_state_partition_specs = jax.tree.map(lambda s: s.sharding, specs)
        trainer._compiled_train_step = trainer._compiled_train_steps.get(
            compiled_train_step_key(trainer, live)
        )
        trainer._jit_train_step = trainer._pjit_train_step()
    return b, n


def aot_compile(trainer: Any) -> None:
    if (mgr := trainer._elastic_manager) is None:
        return
    reconfigure_mesh(trainer, full := trainer._mesh.devices)
    if trainer.config.cache_compiled_train_step is not False:
        trainer._get_compiled_train_step_fn()
        for d in mgr.aot_slice_subsets(trainer._config.elastic_min_slice_count):
            b, n = mgr.compile_with_backoff(
                lambda d=d: (reconfigure_mesh(trainer, d), trainer._get_compiled_train_step_fn())[0]
            )
            trainer._step_log("[ELASTIC][AOT] devices=%d batch=%dx steps=%d", len(d), b, n)
        reconfigure_mesh(trainer, full)


def restore_after_event(trainer: Any) -> None:
    live = trainer._elastic_manager.active_devices
    changed = {d.id for d in live} != {d.id for d in trainer._mesh.devices.flat}
    if trainer._trainer_state is not None and not changed:
        return
    if trainer._elastic_wait_event_type is not None:
        trainer._maybe_record_event(
            measurement.Event.END_ELASTIC_WAIT, trainer._elastic_wait_event_type
        )
        trainer._elastic_wait_event_type = None
    trainer._maybe_record_event(measurement.Event.START_ELASTIC_REINIT)
    try:
        trainer._record_slice_counts(stepping=False)
        trainer._maybe_record_event(measurement.Event.START_ACCELERATOR_INIT)
        try:
            b, n = reconfigure_mesh(trainer, live) if changed else (1, None)
            sfx = f"batch={b}x minibatch_steps={n}" if changed else "unchanged; reusing mesh."
            trainer._step_log("[ELASTIC][SCALE] devices=%s %s", len(live), sfx)
        finally:
            trainer._maybe_record_event(measurement.Event.END_ACCELERATOR_INIT)
        trainer._maybe_record_event(measurement.Event.START_TRAINING_PREPARATION)
        try:
            trainer.checkpointer.cancel()
            if trainer.restore_checkpoint() is None:
                raise RuntimeError("Failed to restore from both snapshot and checkpoint.")
        finally:
            trainer._maybe_record_event(measurement.Event.END_TRAINING_PREPARATION)
    finally:
        trainer._maybe_record_event(measurement.Event.END_ELASTIC_REINIT)
        trainer._record_slice_counts(stepping=True)


def wrap_train_loop(trainer: Any, train_loop: Any) -> Any:
    if (mgr := trainer._elastic_manager) is None:
        return train_loop

    def _in_mesh():
        with trainer.mesh():
            return train_loop()

    kw = dict(minimum_slice_count=trainer._config.elastic_min_slice_count, poll_interval=5)
    return mgr.elastic_retry(
        **kw,
        pre_callback=lambda: restore_after_event(trainer),
        on_elastic_event_callback=trainer._on_elastic_event,
    )(_in_mesh)
