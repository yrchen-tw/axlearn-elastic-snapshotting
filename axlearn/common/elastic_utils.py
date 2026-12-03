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
    cfg.elastic_scale_grad_accumulation = fv.elastic_scale_grad_accumulation
    cfg.checkpointer.skip_uncommitted_checkpoint = False
    if fv.elastic_backup_kind == "snapshot":
        from orbax.checkpoint.experimental.v1.training.pathways import Snapshotter

        dims = getattr(cfg.mesh_shape, "dcn_mesh_shape", cfg.mesh_shape)
        ax = dims.index(-1) if -1 in dims else next((i for i, d in enumerate(dims) if d != 1), 0)
        snap = config.config_for_class(Snapshotter).set(replica_axis_index=ax)
        snap.copy_device_arrays_for_async_transfer = fv.elastic_snapshot_stage_in_hbm
        cfg.checkpointer.set(replica_axis_index=ax, snapshotter=snap)
        cfg.checkpointer.snapshot_every_n_steps = fv.elastic_snapshot_every_n_steps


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


def eval_pad_maskable(evaler: Any) -> bool:
    """Whether `evaler`'s input examples can be masked (cached; see `_is_maskable`).

    Uses `evaler.input.element_spec()`, which builds the eval dataset once. It is only called
    when masking is actually required, i.e. while degraded to a slice count that does not
    divide the total slice count.
    """
    maskable = getattr(evaler, "_elastic_pad_maskable", None)
    if maskable is None:
        try:
            maskable = _is_maskable(evaler.input.element_spec())
        except Exception as e:  # pylint: disable=broad-exception-caught
            logging.warning("[ELASTIC] Cannot inspect eval element_spec of %s: %s", evaler, e)
            maskable = False
        evaler._elastic_pad_maskable = maskable
    return maskable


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
    if total % active != 0 and not eval_pad_maskable(evaler):
        return (
            f"eval inputs have no 'live_targets' or signed 'target_labels' to mask the fill "
            f"padding needed on {active}/{total} slices; it runs whenever the active slice "
            f"count divides {total}"
        )
    return None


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
       metrics. Callers must not run evalers whose inputs are not maskable in that case
       (see `eval_skip_reason`).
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
            if fill is None:
                raise ValueError(
                    f"{k}/{total} active slices need masked fill padding for eval, but the eval "
                    "inputs have no 'live_targets' or signed 'target_labels'."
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


def reconfigure_mesh(trainer: Any, live: Any) -> tuple[int, int]:
    cfg, mgr = trainer._config, trainer._elastic_manager
    if not isinstance(live, np.ndarray):
        live = utils.create_device_mesh(cfg.mesh_shape, devices=live)
    trainer._mesh = jax.sharding.Mesh(live, cfg.mesh_axis_names)
    with trainer.mesh():
        s0 = getattr(cfg.learner.forward_fn_transformation, "steps", 0) or 0
        sc = cfg.elastic_scale_grad_accumulation
        b, n, c = mgr.plan_step_scaling(s0, num_devices=live.size, scale=sc) if mgr else (1, s0, 1)
        trainer._elastic_chunks = c if getattr(trainer, "_chunked_input", False) else 1
        acc = gradient_accumulation.MetricAccumulator.default_config()
        xform = gradient_accumulation.with_minibatch_steps(steps=n, metric_accumulator=acc)
        trainer.learner._forward_fn_transformation = xform if n > 0 else lambda f: f
        specs = trainer._trainer_state_specs
        trainer._trainer_state_partition_specs = jax.tree.map(lambda s: s.sharding, specs)
        trainer._compiled_train_step = trainer._compiled_train_steps.get(
            tuple(d.id for d in live.flat)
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
