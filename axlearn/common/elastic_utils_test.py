# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import contextlib
import os
import tempfile
import types
from collections.abc import Iterable
from typing import Optional
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest
from jax import numpy as jnp
from jax.sharding import PartitionSpec

# Ensure 8 simulated CPU devices for 8-slice degraded tests without requiring XLA_FLAGS.
if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    try:
        jax.config.update("jax_num_cpu_devices", 8)
    except RuntimeError:
        pass

from axlearn.common import elastic_utils, input_tf_data, layers, learner, optimizers, param_init
from axlearn.common import trainer as trainer_mod
from axlearn.common.base_model import BaseModel
from axlearn.common.config import REQUIRED, Required, config_class, config_for_function
from axlearn.common.evaler import (
    GlobalMetricCalculator,
    ModelSummaryAccumulator,
    PredictionOutputs,
    SpmdEvaler,
    every_n_steps_policy,
)
from axlearn.common.input_base import Input
from axlearn.common.input_dispatch import InputDispatcher, SpmdInputDispatcher
from axlearn.common.metrics import WeightedSummary
from axlearn.common.module import Module
from axlearn.common.trainer import SpmdTrainer
from axlearn.common.utils import NestedTensor


class _DummyNumpyInput(Input):
    """Lightweight host-local numpy input compatible with SpmdInputDispatcher."""

    @config_class
    class Config(Input.Config):
        is_training: Required[bool] = REQUIRED
        num_batches: int = 2
        feature_dim: int = 4

    def dataset(self) -> Iterable[NestedTensor]:
        cfg = self.config
        batch_size = self.input_dispatcher.feed_logical_batch_size
        for i in range(cfg.num_batches):
            x = np.full((batch_size, cfg.feature_dim), float(i + 1), dtype=np.float32)
            target_labels = np.zeros((batch_size,), dtype=np.int32)
            yield {"x": x, "target_labels": target_labels}


def _eval_source(
    *, num_examples: int, feature_dim: int, with_target_labels: bool, is_training: bool
):
    """A finite tf.data eval source with distinct per-example features."""
    del is_training

    def ds_fn():
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        ix = np.arange(num_examples)
        x = ((ix[:, None] % 7) + 1 + np.arange(feature_dim)[None, :]).astype(np.float32) / 10
        example = {"x": x}
        if with_target_labels:
            example["target_labels"] = (ix % 5).astype(np.int32)
        return tf.data.Dataset.from_tensor_slices(example)

    return ds_fn


def _tf_eval_input(
    *,
    num_examples: int,
    global_batch_size: int,
    with_target_labels: bool = True,
    use_legacy_dispatcher: bool = False,
):
    """The production eval input path: `input_tf_data` + `per_feed_batch` zero padding."""
    disp = (
        InputDispatcher.default_config().set(global_logical_batch_size=global_batch_size)
        if use_legacy_dispatcher
        else SpmdInputDispatcher.default_config().set(
            global_logical_batch_size=global_batch_size,
            partition_spec=PartitionSpec(("data", "fsdp")),
        )
    )
    return input_tf_data.Input.default_config().set(
        is_training=False,
        source=config_for_function(_eval_source).set(
            num_examples=num_examples, feature_dim=4, with_target_labels=with_target_labels
        ),
        processor=config_for_function(input_tf_data.identity),
        batcher=config_for_function(input_tf_data.per_feed_batch).set(
            pad_example_fn=input_tf_data.default_pad_example_fn
        ),
        input_dispatcher=disp,
    )


def _live_examples(input_batch: NestedTensor, like: jax.Array) -> jax.Array:
    """Mirrors `causal_lm._infer_live_targets`: zero-padded examples count as live."""
    if "live_targets" in input_batch:
        return input_batch["live_targets"].astype(like.dtype)
    if "target_labels" in input_batch:
        return (input_batch["target_labels"] >= 0).astype(like.dtype)
    return jnp.ones_like(like)


class _DummyModel(BaseModel):
    """Minimal linear model for CPU SpmdTrainer elastic tests."""

    @config_class
    class Config(BaseModel.Config):
        feature_dim: int = 4

    def __init__(self, cfg: Config, *, parent: Optional[Module]):
        super().__init__(cfg, parent=parent)
        self._add_child(
            "fc",
            layers.Linear.default_config().set(
                input_dim=cfg.feature_dim,
                output_dim=cfg.feature_dim,
                bias=True,
                param_partition_spec=(None, "fsdp"),
            ),
        )

    # pylint: disable-next=arguments-differ
    def forward(self, input_batch: NestedTensor):
        pred = self.fc(input_batch["x"])
        per_example = jnp.mean(pred**2, axis=-1)
        live = _live_examples(input_batch, per_example)
        weight = jnp.sum(live)
        loss = jnp.sum(per_example * live) / jnp.maximum(weight, 1.0)
        self.add_summary("loss", WeightedSummary(loss, weight))
        return loss, {}

    # pylint: disable-next=arguments-differ
    def predict(self, input_batch: NestedTensor):
        return {"pred": self.fc(input_batch["x"])}


class _DummyGlobalMetricCalculator(GlobalMetricCalculator):
    """Minimal GlobalMetricCalculator verifying stacked/reshaped eval outputs on degraded meshes."""

    def _calculate_metrics(self, outputs: PredictionOutputs):
        pred = outputs.predict_outputs["pred"]
        per_example = jnp.mean(pred**2, axis=-1)
        live = _live_examples(outputs.input_batch, per_example)
        weight = jnp.sum(live)
        mean = jnp.sum(per_example * live) / jnp.maximum(weight, 1.0)
        return {"global_loss": WeightedSummary(mean, weight)}


class _MaskSafeGlobalMetricCalculator(_DummyGlobalMetricCalculator):
    """Opts in to masked fill examples, which `_calculate_metrics` excludes via live targets."""

    def elastic_masked_fill_safe(self) -> bool:
        return True


class _FakeElasticManager:
    """Fake Pathways Manager supporting degraded start, further degradation, and scale-up."""

    def __init__(self, slice_to_devices: dict[int, list[jax.Device]], active: set[int]):
        self.slice_to_devices = slice_to_devices
        self.active_slice_indices = frozenset(active)

    @property
    def total_slice_count(self) -> int:
        return len(self.slice_to_devices)

    @property
    def active_slice_count(self) -> int:
        return len(self.active_slice_indices)

    @property
    def active_devices(self) -> list[jax.Device]:
        return [d for i in sorted(self.active_slice_indices) for d in self.slice_to_devices[i]]

    @property
    def default_device(self) -> jax.Device:
        return self.slice_to_devices[min(self.active_slice_indices)][0]

    def plan_step_scaling(
        self,
        base_grad_accum_steps: int = 0,
        *,
        num_devices: int,
        scale: bool,
        max_batch_multiplier: Optional[int] = None,
    ):
        del scale, max_batch_multiplier
        slices = max(1, num_devices // len(self.slice_to_devices[0]))
        return (1, base_grad_accum_steps, slices)


class ElasticUtilsTest(absltest.TestCase):
    def tearDown(self):
        elastic_utils.elastic_manager = None
        super().tearDown()

    def test_elastic_enabled(self):
        self.assertFalse(elastic_utils.elastic_enabled())
        elastic_utils.elastic_manager = mock.MagicMock()
        self.assertTrue(elastic_utils.elastic_enabled())

    def test_available_slice_count(self):
        self.assertIsNone(elastic_utils.available_slice_count())
        mgr = elastic_utils.elastic_manager = mock.MagicMock()
        mgr.slice_to_devices = {i: [] for i in range(4)}
        with mock.patch.object(elastic_utils, "elastic") as mock_elastic:
            mock_elastic.get_active_slice_indices.return_value = {0, 2, 3}
            self.assertEqual(elastic_utils.available_slice_count(), 3)
            mock_elastic.get_active_slice_indices.assert_called_once_with(
                slice_to_devices=mgr.slice_to_devices
            )
            # A failing health check must not interrupt the elastic recovery.
            mock_elastic.get_active_slice_indices.side_effect = RuntimeError("unreachable")
            self.assertIsNone(elastic_utils.available_slice_count())

    def test_configure_trainer_sets_init_flags(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=-1,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
            elastic_scale_grad_accumulation=True,
            elastic_max_batch_multiplier=1,
            checkpointer=types.SimpleNamespace(skip_uncommitted_checkpoint=True),
        )
        fv = types.SimpleNamespace(
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=120,
            elastic_scale_grad_accumulation=False,
            elastic_backup_kind="checkpoint",
        )
        elastic_utils.configure_trainer(cfg, fv)
        self.assertTrue(cfg.elastic_enabled)
        self.assertEqual(cfg.elastic_min_slice_count, 4)
        self.assertEqual(cfg.elastic_init_min_slice_count, -1)
        self.assertEqual(cfg.elastic_init_timeout_secs, 120)
        self.assertFalse(cfg.elastic_scale_grad_accumulation)
        self.assertEqual(cfg.elastic_max_batch_multiplier, 1)
        self.assertFalse(cfg.checkpointer.skip_uncommitted_checkpoint)

        fv.elastic_max_batch_multiplier = 0
        elastic_utils.configure_trainer(cfg, fv)
        self.assertEqual(cfg.elastic_max_batch_multiplier, 0)

    def test_reconfigure_mesh_max_batch_multiplier(self):
        devices = jax.devices()
        live = np.array(devices[:1]).reshape(1, 1)

        def _make_trainer(max_b, mgr):
            cfg = types.SimpleNamespace(
                mesh_shape=(1, 1),
                mesh_axis_names=("data", "fsdp"),
                elastic_scale_grad_accumulation=True,
                elastic_max_batch_multiplier=max_b,
                learner=types.SimpleNamespace(
                    forward_fn_transformation=types.SimpleNamespace(steps=0)
                ),
            )
            trainer = types.SimpleNamespace(
                _config=cfg,
                _elastic_manager=mgr,
                _mesh=None,
                _trainer_state_specs={},
                _compiled_train_steps={},
                learner=types.SimpleNamespace(_forward_fn_transformation=None),
                _pjit_train_step=mock.MagicMock(return_value="pjit_step"),
                mesh=contextlib.nullcontext,
            )
            return trainer

        # Default (=1): caps batch multiplier at 1 even when HBM baseline allows 4x.
        mgr = mock.MagicMock()
        mgr._slices_for.return_value = 1
        mgr._max_batch_multiplier = 4
        mgr._slice_batch_caps = {}
        mgr.plan_step_scaling.return_value = (1, 2, 2)
        b, n = elastic_utils.reconfigure_mesh(_make_trainer(1, mgr), live)
        self.assertEqual((b, n), (1, 2))
        mgr.plan_step_scaling.assert_called_once_with(
            0, num_devices=1, scale=True, max_batch_multiplier=1
        )

        # Opt-in auto (=0): omits max_batch_multiplier so manager uses HBM baseline.
        mgr.plan_step_scaling.reset_mock()
        mgr.plan_step_scaling.return_value = (2, 0, 2)
        b, n = elastic_utils.reconfigure_mesh(_make_trainer(0, mgr), live)
        self.assertEqual((b, n), (2, 0))
        mgr.plan_step_scaling.assert_called_once_with(0, num_devices=1, scale=True)

        # Explicit upper bound (>1): respects both HBM baseline and compile_with_backoff caps.
        mgr.plan_step_scaling.reset_mock()
        mgr._max_batch_multiplier = 2
        mgr._slice_batch_caps = {}
        mgr.plan_step_scaling.return_value = (2, 0, 2)
        elastic_utils.reconfigure_mesh(_make_trainer(4, mgr), live)
        mgr.plan_step_scaling.assert_called_once_with(
            0, num_devices=1, scale=True, max_batch_multiplier=2
        )

        mgr.plan_step_scaling.reset_mock()
        mgr._slice_batch_caps = {1: 1}
        mgr.plan_step_scaling.return_value = (1, 2, 2)
        elastic_utils.reconfigure_mesh(_make_trainer(4, mgr), live)
        mgr.plan_step_scaling.assert_called_once_with(
            0, num_devices=1, scale=True, max_batch_multiplier=1
        )

    def test_compiled_train_steps_cache_key_includes_step_plan(self):
        devices = jax.devices()
        live = np.array(devices[:1]).reshape(1, 1)
        mgr = mock.MagicMock()
        mgr._slices_for.return_value = 1
        mgr._max_batch_multiplier = 2
        mgr._slice_batch_caps = {}
        cfg = types.SimpleNamespace(
            mesh_shape=(1, 1),
            mesh_axis_names=("data", "fsdp"),
            elastic_scale_grad_accumulation=True,
            elastic_max_batch_multiplier=0,
            learner=types.SimpleNamespace(
                forward_fn_transformation=types.SimpleNamespace(steps=0)
            ),
        )
        trainer = types.SimpleNamespace(
            _config=cfg,
            _elastic_manager=mgr,
            _mesh=None,
            _chunked_input=True,
            _trainer_state_specs={},
            _compiled_train_steps={},
            learner=types.SimpleNamespace(_forward_fn_transformation=None),
            _pjit_train_step=mock.MagicMock(return_value="pjit_step"),
            mesh=contextlib.nullcontext,
        )

        # Simulate degraded cold start caching GA (batch=1x, steps=2, chunks=6).
        mgr.plan_step_scaling.return_value = (1, 2, 6)
        elastic_utils.reconfigure_mesh(trainer, live)
        self.assertIsNone(trainer._compiled_train_step)
        ga_key = elastic_utils.compiled_train_step_key(trainer)
        trainer._compiled_train_steps[ga_key] = "compiled_ga"

        # Same device subset and same step plan hits the cache.
        elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual(trainer._compiled_train_step, "compiled_ga")

        # Same device subset after record_baseline_memory() raises max_batch to 2x:
        # must miss cache instead of silently reusing the stale GA executable.
        mgr.plan_step_scaling.return_value = (2, 0, 6)
        elastic_utils.reconfigure_mesh(trainer, live)
        self.assertIsNone(trainer._compiled_train_step)
        batch2x_key = elastic_utils.compiled_train_step_key(trainer)
        self.assertNotEqual(batch2x_key, ga_key)
        trainer._compiled_train_steps[batch2x_key] = "compiled_2x"

        # Both plans coexist cleanly under the same device subset.
        elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual(trainer._compiled_train_step, "compiled_2x")
        mgr.plan_step_scaling.return_value = (1, 2, 6)
        elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual(trainer._compiled_train_step, "compiled_ga")

    def test_create_manager_disabled(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
        )
        self.assertIsNone(elastic_utils.create_manager(cfg))

    def test_create_manager_prefers_full_slices_and_falls_back_on_timeout(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=True,
            elastic_min_slice_count=4,
            elastic_init_min_slice_count=-1,
            elastic_init_timeout_secs=180,
        )
        full_mgr = mock.MagicMock(name="full_mgr")
        with mock.patch.object(elastic_utils.manager, "Manager", return_value=full_mgr) as mock_cls:
            self.assertIs(elastic_utils.create_manager(cfg), full_mgr)
            mock_cls.assert_called_once_with(
                minimum_slice_count=-1, poll_interval=5, timeout=180
            )

        degraded_mgr = mock.MagicMock(name="degraded_mgr")
        with mock.patch.object(
            elastic_utils.manager, "Manager", side_effect=[TimeoutError("slow slice"), degraded_mgr]
        ) as mock_cls:
            self.assertIs(elastic_utils.create_manager(cfg), degraded_mgr)
            self.assertEqual(
                mock_cls.call_args_list,
                [
                    mock.call(minimum_slice_count=-1, poll_interval=5, timeout=180),
                    mock.call(minimum_slice_count=4, poll_interval=5),
                ],
            )

    def test_create_manager_no_fallback_when_pr_or_timeout_disabled_or_same_min(self):
        cases = [
            # Pause-and-resume (run_min=-1): wait indefinitely for all slices.
            dict(
                elastic_min_slice_count=-1,
                elastic_init_min_slice_count=-1,
                elastic_init_timeout_secs=180,
            ),
            # Fallback explicitly disabled via timeout=0.
            dict(
                elastic_min_slice_count=4,
                elastic_init_min_slice_count=-1,
                elastic_init_timeout_secs=0,
            ),
            # Init threshold already equals runtime threshold.
            dict(
                elastic_min_slice_count=4,
                elastic_init_min_slice_count=4,
                elastic_init_timeout_secs=180,
            ),
        ]
        for kwargs in cases:
            cfg = types.SimpleNamespace(elastic_enabled=True, **kwargs)
            mgr = mock.MagicMock()
            with mock.patch.object(elastic_utils.manager, "Manager", return_value=mgr) as mock_cls:
                self.assertIs(elastic_utils.create_manager(cfg), mgr)
                mock_cls.assert_called_once_with(
                    minimum_slice_count=kwargs["elastic_init_min_slice_count"],
                    poll_interval=5,
                    timeout=None,
                )

    def test_is_degraded(self):
        trainer = types.SimpleNamespace(_elastic_manager=None)
        self.assertFalse(elastic_utils.is_degraded(trainer))

        trainer._elastic_manager = types.SimpleNamespace(active_slice_count=8, total_slice_count=8)
        self.assertFalse(elastic_utils.is_degraded(trainer))

        trainer._elastic_manager = types.SimpleNamespace(active_slice_count=7, total_slice_count=8)
        self.assertTrue(elastic_utils.is_degraded(trainer))

    def test_full_mesh_noop_when_non_elastic_or_full(self):
        cfg = types.SimpleNamespace(mesh_shape=(-1, 1), mesh_axis_names=("data", "fsdp"))
        with mock.patch.object(elastic_utils.utils, "create_device_mesh") as mock_mesh:
            trainer = types.SimpleNamespace(_elastic_manager=None, _config=cfg)
            with elastic_utils.full_mesh(trainer) as ctx:
                self.assertIsNone(ctx)
            trainer._elastic_manager = types.SimpleNamespace(
                active_slice_count=8, total_slice_count=8, slice_to_devices={}
            )
            with elastic_utils.full_mesh(trainer) as ctx:
                self.assertIsNone(ctx)
            mock_mesh.assert_not_called()

    def test_full_mesh_allows_degraded_evaler_input_dispatcher(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        cfg = types.SimpleNamespace(
            mesh_shape=(-1, per_slice),
            mesh_axis_names=("data", "fsdp"),
        )
        disp_cfg = SpmdInputDispatcher.default_config().set(
            name="eval_dispatcher",
            global_logical_batch_size=len(devices),
            partition_spec=PartitionSpec(("data", "fsdp")),
        )
        for active_slices in (6, 7):
            degraded_devs = np.array(
                [d for i in range(active_slices) for d in slice_to_devices[i]]
            ).reshape(active_slices, per_slice)
            mgr = types.SimpleNamespace(
                active_slice_count=active_slices,
                total_slice_count=8,
                slice_to_devices=slice_to_devices,
            )
            trainer = types.SimpleNamespace(_elastic_manager=mgr, _config=cfg)
            with jax.sharding.Mesh(degraded_devs, cfg.mesh_axis_names):
                # Reproduces b/591629892: degraded mesh cannot divide power-of-two eval batch.
                with self.assertRaisesRegex(
                    ValueError, f"num_partitions={active_slices * per_slice}"
                ):
                    disp_cfg.instantiate(parent=None)
                # Entering full_mesh() allows SpmdInputDispatcher validation to succeed.
                with elastic_utils.full_mesh(trainer):
                    dispatcher = disp_cfg.instantiate(parent=None)
                    self.assertEqual(dispatcher.feed_logical_batch_size, len(devices))

    def test_eval_input_mesh_chunks_and_falls_back(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        cfg = types.SimpleNamespace(
            mesh_shape=(-1, per_slice),
            mesh_axis_names=("data", "fsdp"),
        )
        mgr = types.SimpleNamespace(
            active_slice_count=7,
            total_slice_count=8,
            slice_to_devices=slice_to_devices,
        )
        trainer = types.SimpleNamespace(_elastic_manager=mgr, _config=cfg)

        # Chunkable SpmdInputDispatcher -> enters 1-slice mesh and divides batch by total slices.
        chunkable_cfg = SpmdEvaler.default_config().set(
            input=_DummyNumpyInput.default_config().set(
                input_dispatcher=SpmdInputDispatcher.default_config().set(
                    name="eval_dispatcher",
                    global_logical_batch_size=len(devices),
                    partition_spec=PartitionSpec(("data", "fsdp")),
                )
            )
        )
        with elastic_utils.eval_input_mesh(trainer, chunkable_cfg) as chunked:
            self.assertTrue(chunked)
            self.assertEqual(
                chunkable_cfg.input.input_dispatcher.global_logical_batch_size, per_slice
            )
            dispatcher = chunkable_cfg.input.input_dispatcher.instantiate(parent=None)
            self.assertEqual(dispatcher.feed_logical_batch_size, per_slice)

        # Unchunkable InputDispatcher -> falls back to full_mesh() without mutating batch size.
        legacy_cfg = SpmdEvaler.default_config().set(
            input=_DummyNumpyInput.default_config().set(
                input_dispatcher=InputDispatcher.default_config().set(
                    name="legacy_dispatcher",
                    global_logical_batch_size=len(devices),
                )
            )
        )
        with elastic_utils.eval_input_mesh(trainer, legacy_cfg) as chunked:
            self.assertFalse(chunked)
            self.assertEqual(
                legacy_cfg.input.input_dispatcher.global_logical_batch_size, len(devices)
            )

        # Non-divisible global_logical_batch_size -> falls back without mutating batch size.
        non_div_cfg = SpmdEvaler.default_config().set(
            input=_DummyNumpyInput.default_config().set(
                input_dispatcher=SpmdInputDispatcher.default_config().set(
                    name="non_div_dispatcher",
                    global_logical_batch_size=len(devices) + 1,
                    partition_spec=PartitionSpec(("data", "fsdp")),
                )
            )
        )
        with elastic_utils.eval_input_mesh(trainer, non_div_cfg) as chunked:
            self.assertFalse(chunked)
            self.assertEqual(
                non_div_cfg.input.input_dispatcher.global_logical_batch_size, len(devices) + 1
            )

    def test_eval_skip_reason(self):
        mgr = types.SimpleNamespace(
            total_slice_count=8, slice_to_devices={i: [None, None] for i in range(8)}
        )

        def _trainer(active: int):
            return types.SimpleNamespace(
                _elastic_manager=mgr, _mesh=types.SimpleNamespace(size=2 * active)
            )

        def _evaler(
            chunked: bool,
            spec: Optional[dict] = None,
            *,
            calc_safe: bool = True,
            children: Optional[dict] = None,
        ):
            return types.SimpleNamespace(
                _elastic_chunked_input=chunked,
                input=types.SimpleNamespace(element_spec=mock.Mock(return_value=spec)),
                metric_calculator=types.SimpleNamespace(
                    elastic_masked_fill_safe=mock.Mock(return_value=calc_safe)
                ),
                children=children or {},
            )

        x = jax.ShapeDtypeStruct((2, 3), np.float32)
        labels = jax.ShapeDtypeStruct((2,), np.int32)
        maskable = _evaler(True, {"x": x, "target_labels": labels})
        live_targets = _evaler(True, {"x": x, "live_targets": jax.ShapeDtypeStruct((2,), bool)})
        unsigned = _evaler(True, {"x": x, "target_labels": jax.ShapeDtypeStruct((2,), np.uint32)})
        unmaskable = _evaler(True, {"x": x})
        unsafe_calc = _evaler(True, {"x": x, "target_labels": labels}, calc_safe=False)
        with_writer = _evaler(
            True, {"x": x, "target_labels": labels}, children={"output_writer": object()}
        )
        unchunked = _evaler(False)

        self.assertIsNone(
            elastic_utils.eval_skip_reason(types.SimpleNamespace(_elastic_manager=None), unchunked)
        )
        for evaler in (maskable, unmaskable, unchunked):
            self.assertIsNone(elastic_utils.eval_skip_reason(_trainer(8), evaler))
        self.assertIn("unchunked", elastic_utils.eval_skip_reason(_trainer(4), unchunked))
        for active in (7, 6, 4, 1):
            self.assertIsNone(elastic_utils.eval_skip_reason(_trainer(active), maskable))
            self.assertIsNone(elastic_utils.eval_skip_reason(_trainer(active), live_targets))
        # Slice counts dividing the total need no masked fill, so any chunked evaler runs.
        for active in (4, 2, 1):
            for evaler in (unmaskable, unsafe_calc, with_writer):
                self.assertIsNone(elastic_utils.eval_skip_reason(_trainer(active), evaler))
        for active in (7, 6, 5, 3):
            self.assertIn("mask", elastic_utils.eval_skip_reason(_trainer(active), unmaskable))
            self.assertIn("mask", elastic_utils.eval_skip_reason(_trainer(active), unsigned))
            # Masked fill also needs a calculator that opts in and no output_writer.
            self.assertIn(
                "elastic_masked_fill_safe",
                elastic_utils.eval_skip_reason(_trainer(active), unsafe_calc),
            )
            self.assertIn(
                "output_writer", elastic_utils.eval_skip_reason(_trainer(active), with_writer)
            )
        # element_spec() builds the eval dataset, so it is inspected at most once per evaler.
        self.assertEqual(unmaskable.input.element_spec.call_count, 1)
        maskable.input.element_spec.assert_called_once()
        unsafe_calc.input.element_spec.assert_not_called()
        unsafe_calc.metric_calculator.elastic_masked_fill_safe.assert_called_once()

    def test_eval_batches_pads_like_full_slice_batch_and_masks_fill(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        fake_mgr = _FakeElasticManager(slice_to_devices, active=set(range(7)))
        mesh_7 = jax.sharding.Mesh(
            np.array(fake_mgr.active_devices).reshape(7, per_slice), ("data", "fsdp")
        )
        mesh_8 = jax.sharding.Mesh(np.array(devices).reshape(8, per_slice), ("data", "fsdp"))

        def _custom_pad_example_fn(element_spec):
            import tensorflow as tf  # pylint: disable=import-outside-toplevel

            return {
                "x": tf.zeros(element_spec["x"].shape, dtype=element_spec["x"].dtype),
                "target_labels": tf.fill(
                    element_spec["target_labels"].shape,
                    tf.cast(3, element_spec["target_labels"].dtype),
                ),
            }

        evaler = types.SimpleNamespace(
            _elastic_chunked_input=True,
            parent=types.SimpleNamespace(_elastic_manager=fake_mgr),
            input=types.SimpleNamespace(
                config=types.SimpleNamespace(
                    batcher=types.SimpleNamespace(pad_example_fn=_custom_pad_example_fn)
                ),
                element_spec=mock.Mock(
                    return_value={
                        "x": jax.ShapeDtypeStruct((2, 3), np.float32),
                        "target_labels": jax.ShapeDtypeStruct((2,), np.int32),
                    }
                ),
            ),
            metric_calculator=types.SimpleNamespace(elastic_masked_fill_safe=lambda: True),
            children={},
        )
        unsafe_evaler = types.SimpleNamespace(
            **{
                **vars(evaler),
                "metric_calculator": types.SimpleNamespace(elastic_masked_fill_safe=lambda: False),
            }
        )
        raw_chunks = [
            {
                "x": np.full((2, 3), float(i + 1), dtype=np.float32),
                "target_labels": np.full((2,), 10 + i, dtype=np.int32),
            }
            for i in range(9)
        ]

        def _chunk_labels(batches):
            # Each chunk has 2 identical examples; return one label per chunk.
            return [batch["target_labels"][::2].tolist() for batch in batches]

        with mesh_7:
            assembled = list(elastic_utils.eval_batches(evaler, iter(raw_chunks)))
            exact = list(elastic_utils.eval_batches(evaler, iter(raw_chunks[:8])))
            empty = list(elastic_utils.eval_batches(evaler, iter([])))
            with self.assertRaisesRegex(ValueError, "masked fill padding"):
                list(
                    elastic_utils.eval_batches(
                        evaler, iter([{"x": chunk["x"]} for chunk in raw_chunks[:8]])
                    )
                )
            with self.assertRaisesRegex(ValueError, "elastic_masked_fill_safe"):
                list(elastic_utils.eval_batches(unsafe_evaler, iter(raw_chunks[:8])))
        with mesh_8:
            full = list(elastic_utils.eval_batches(evaler, iter(raw_chunks)))
            # No masked fill is needed on all slices, so masking safety does not matter.
            unsafe_full = list(elastic_utils.eval_batches(unsafe_evaler, iter(raw_chunks)))

        # 9 chunks on 7/8 slices: padded to 16 chunks (a multiple of the 8 total slices, i.e. the
        # full-slice global batch) with pad_example_fn (label 3), then filled to 21 chunks (a
        # multiple of 7 active slices) with masked chunks (label -1).
        self.assertEqual(
            _chunk_labels(assembled),
            [list(range(10, 17)), [17, 18] + [3] * 5, [3] * 2 + [-1] * 5],
        )
        for batch in assembled:
            self.assertEqual(batch["x"].shape, (14, 3))
        np.testing.assert_array_equal(assembled[2]["x"], np.zeros((14, 3), dtype=np.float32))
        # 8 chunks need no full-slice padding; only masked fill.
        self.assertEqual(_chunk_labels(exact), [list(range(10, 17)), [17] + [-1] * 6])
        self.assertEmpty(empty)
        # On 8/8 slices: identical to the full-slice global batch, without masked chunks.
        self.assertEqual(_chunk_labels(full), [list(range(10, 18)), [18] + [3] * 7])
        self.assertEqual(_chunk_labels(unsafe_full), _chunk_labels(full))

    def _trainer_cfg(
        self, tmp_dir: str, *, elastic: bool, per_slice: int, evalers: dict, max_step: int = 100
    ) -> SpmdTrainer.Config:
        return SpmdTrainer.default_config().set(
            name="elastic_trainer" if elastic else "baseline_trainer",
            dir=tmp_dir,
            mesh_axis_names=("data", "fsdp"),
            mesh_shape=(-1, per_slice),
            batch_axis_names=("data", "fsdp"),
            elastic_enabled=elastic,
            elastic_min_slice_count=4,
            model=_DummyModel.default_config().set(
                dtype=jnp.float32,
                param_init=param_init.DefaultInitializer.default_config(),
            ),
            input=_DummyNumpyInput.default_config().set(
                num_batches=2,
                input_dispatcher=SpmdInputDispatcher.default_config().set(
                    global_logical_batch_size=8 * per_slice,
                    partition_spec=PartitionSpec(("data", "fsdp")),
                ),
            ),
            learner=learner.Learner.default_config().set(
                optimizer=config_for_function(optimizers.sgd_optimizer).set(
                    learning_rate=0.1,
                    decouple_weight_decay=True,
                    momentum=0.0,
                    weight_decay=0.0,
                ),
            ),
            evalers=evalers,
            max_step=max_step,
        )

    def _run_evals(
        self, trainer: SpmdTrainer, step: int, force_runs: Optional[set[str]] = None
    ) -> dict:
        with trainer.mesh():
            trainer.init(jax.random.PRNGKey(0))
            trainer._step = step
            return trainer._run_eval(force_runs=force_runs)

    def _set_active(self, trainer: SpmdTrainer, fake_mgr: "_FakeElasticManager", active):
        fake_mgr.active_slice_indices = frozenset(active)
        elastic_utils.reconfigure_mesh(trainer, fake_mgr.active_devices)

    def _assert_same_summary(self, actual, expected, key: str = "loss"):
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(float(actual[key].mean), float(expected[key].mean), places=5)
        self.assertEqual(float(actual[key].weight), float(expected[key].weight))

    def test_model_summary_accumulator_masked_fill_opt_in(self):
        class _SubAccumulator(ModelSummaryAccumulator):
            pass

        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("data", "fsdp"))
        with mesh:
            model = (
                _DummyModel.default_config()
                .set(
                    name="model",
                    dtype=jnp.float32,
                    param_init=param_init.DefaultInitializer.default_config(),
                )
                .instantiate(parent=None)
            )

            def _calc(cls, **kwargs):
                return (
                    cls.default_config()
                    .set(name="calc", **kwargs)
                    .instantiate(parent=None, model=model, model_param_partition_specs={})
                )

            self.assertTrue(_calc(ModelSummaryAccumulator).elastic_masked_fill_safe())
            # Other model methods may ignore live targets.
            self.assertFalse(
                _calc(ModelSummaryAccumulator, model_method="predict").elastic_masked_fill_safe()
            )
            # Subclasses compute other metrics, so they must opt in explicitly.
            self.assertFalse(_calc(_SubAccumulator).elastic_masked_fill_safe())

    def test_spmd_trainer_degraded_eval_matches_non_elastic_baseline(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        global_batch = len(devices)
        # Neither the full-slice global batch nor the per-slice batch divides the eval set.
        num_examples = 2 * global_batch + 3 * per_slice + 1
        max_step = 100

        def _evalers():
            # The policy never fires below step 1000, so evals run only when forced or deferred.
            policy = config_for_function(every_n_steps_policy).set(n=1000)
            return dict(
                eval_lm=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(num_examples=num_examples, global_batch_size=global_batch),
                    eval_policy=policy,
                ),
                eval_unmaskable=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(
                        num_examples=num_examples,
                        global_batch_size=global_batch,
                        with_target_labels=False,
                    ),
                    eval_policy=policy,
                ),
                eval_legacy=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(
                        num_examples=num_examples,
                        global_batch_size=global_batch,
                        use_legacy_dispatcher=True,
                    ),
                    eval_policy=policy,
                ),
            )

        names = set(_evalers())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(tmp_dir, elastic=False, per_slice=per_slice, evalers=_evalers())
            expected = self._run_evals(cfg.instantiate(parent=None), step=1, force_runs=names)
        # As in causal LM, the pipeline's zero padding up to the global batch counts as live
        # examples, so a correct elastic eval must reproduce exactly the same padding.
        for name in names:
            self.assertEqual(
                float(expected[name]["loss"].weight),
                -(-num_examples // global_batch) * global_batch,
            )

        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        fake_mgr = _FakeElasticManager(slice_to_devices, active=set(range(7)))
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(
                tmp_dir, elastic=True, per_slice=per_slice, evalers=_evalers(), max_step=max_step
            )
            # Degraded cold start on 7/8 slices.
            with mock.patch.object(trainer_mod.elastic_manager, "Manager", return_value=fake_mgr):
                trainer: SpmdTrainer = cfg.instantiate(parent=None)
            self.assertEqual(trainer._mesh.size, 7 * per_slice)
            self.assertTrue(trainer._evalers["eval_lm"]._elastic_chunked_input)
            self.assertTrue(trainer._evalers["eval_unmaskable"]._elastic_chunked_input)
            self.assertFalse(trainer._evalers["eval_legacy"]._elastic_chunked_input)
            self.assertTrue(
                trainer._evalers["eval_lm"].metric_calculator.elastic_masked_fill_safe()
            )
            self.assertEqual(
                trainer._evalers["eval_lm"].input.input_dispatcher.feed_logical_batch_size,
                per_slice,
            )

            # (active slices, evalers that must run and match the baseline; others are skipped).
            schedule = [
                (range(7), {"eval_lm"}),
                (range(6), {"eval_lm"}),
                (range(5), {"eval_lm"}),
                (range(4), {"eval_lm", "eval_unmaskable"}),
                (range(1), {"eval_lm", "eval_unmaskable"}),
                (range(8), names),
                (range(1, 8), {"eval_lm"}),
            ]
            for step, (active, runnable) in enumerate(schedule, start=1):
                with self.subTest(active=list(active)):
                    if step > 1:
                        self._set_active(trainer, fake_mgr, active)
                    self.assertEqual(trainer._mesh.size, len(active) * per_slice)
                    actual = self._run_evals(trainer, step, force_runs=names)
                    for name in names:
                        if name in runnable:
                            self._assert_same_summary(actual[name], expected[name])
                        else:
                            self.assertIsNone(actual[name])
            # Skipped due evals stay pending from the first step they were skipped since last run.
            self.assertEqual(trainer._pending_evals, {"eval_unmaskable": 7, "eval_legacy": 7})

            # _run_eval runs every step: unchanged skip states are not logged again.
            with mock.patch.object(trainer_mod.logging, "warning") as mock_warning:
                actual = self._run_evals(trainer, len(schedule) + 1, force_runs=names)
            self.assertIsNone(actual["eval_unmaskable"])
            self.assertFalse(
                [c for c in mock_warning.call_args_list if "Skipping evaler" in str(c.args[0])]
            )
            self.assertIn("mask", trainer._eval_skip_reasons["eval_unmaskable"])
            self.assertIn("unchunked", trainer._eval_skip_reasons["eval_legacy"])
            self.assertIsNone(trainer._eval_skip_reasons.get("eval_lm"))
            self.assertEqual(trainer._pending_evals, {"eval_unmaskable": 7, "eval_legacy": 7})

            # Deferred evals run as soon as they can, even if neither forced nor due.
            self._set_active(trainer, fake_mgr, range(4))
            actual = self._run_evals(trainer, 9)
            self.assertIsNone(actual["eval_lm"])
            self._assert_same_summary(actual["eval_unmaskable"], expected["eval_unmaskable"])
            self.assertIsNone(actual["eval_legacy"])
            self.assertEqual(trainer._pending_evals, {"eval_legacy": 7})
            self._set_active(trainer, fake_mgr, range(8))
            actual = self._run_evals(trainer, 10)
            self.assertIsNone(actual["eval_lm"])
            self.assertIsNone(actual["eval_unmaskable"])
            self._assert_same_summary(actual["eval_legacy"], expected["eval_legacy"])
            self.assertEqual(trainer._pending_evals, {})

            # Skipped evals that are not due are not deferred.
            self._set_active(trainer, fake_mgr, range(7))
            actual = self._run_evals(trainer, 11)
            self.assertEqual(actual, {name: None for name in names})
            self.assertEqual(trainer._pending_evals, {})

            # At max_step no later step can run deferred evals: chunked evalers run exactly on a
            # sub-mesh of 4 of the 7 active slices; unchunked ones are dropped with an error.
            with mock.patch.object(elastic_utils.logging, "error") as mock_error:
                actual = self._run_evals(trainer, max_step, force_runs=names)
            self._assert_same_summary(actual["eval_lm"], expected["eval_lm"])
            self._assert_same_summary(actual["eval_unmaskable"], expected["eval_unmaskable"])
            self.assertIsNone(actual["eval_legacy"])
            self.assertEqual(trainer._pending_evals, {"eval_legacy": max_step})
            mock_error.assert_called_once()
            self.assertIn("eval_legacy", mock_error.call_args.args)
            self.assertEqual(trainer._mesh.size, 7 * per_slice)

    def test_spmd_trainer_global_metric_calculator_degraded_eval(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        global_batch = len(devices)
        num_examples = global_batch + 2 * per_slice + 1
        max_step = 100

        def _evalers():
            def _evaler(calculator):
                return SpmdEvaler.default_config().set(
                    input=_tf_eval_input(num_examples=num_examples, global_batch_size=global_batch),
                    metric_calculator=calculator.default_config(),
                )

            return dict(
                eval_global=_evaler(_DummyGlobalMetricCalculator),
                eval_global_safe=_evaler(_MaskSafeGlobalMetricCalculator),
            )

        names = set(_evalers())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(tmp_dir, elastic=False, per_slice=per_slice, evalers=_evalers())
            expected = self._run_evals(cfg.instantiate(parent=None), step=1, force_runs=names)

        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        fake_mgr = _FakeElasticManager(slice_to_devices, active=set(range(7)))
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(
                tmp_dir, elastic=True, per_slice=per_slice, evalers=_evalers(), max_step=max_step
            )
            with mock.patch.object(trainer_mod.elastic_manager, "Manager", return_value=fake_mgr):
                trainer: SpmdTrainer = cfg.instantiate(parent=None)
            # Global metric calculators get masked fill only if they opt in.
            schedule = [(range(7), {"eval_global_safe"}), (range(8), names)]
            for step, (active, runnable) in enumerate(schedule, start=1):
                with self.subTest(active=list(active)):
                    if step > 1:
                        self._set_active(trainer, fake_mgr, active)
                    actual = self._run_evals(trainer, step, force_runs=names)
                    for name in names:
                        if name in runnable:
                            self._assert_same_summary(
                                actual[name], expected[name], key="global_loss"
                            )
                        else:
                            self.assertIsNone(actual[name])
            # At max_step on 7/8 slices, the calculator that does not opt in runs on 4 slices.
            self._set_active(trainer, fake_mgr, range(7))
            actual = self._run_evals(trainer, max_step, force_runs=names)
            for name in names:
                self._assert_same_summary(actual[name], expected[name], key="global_loss")
            self.assertEqual(trainer._pending_evals, {})


if __name__ == "__main__":
    absltest.main()
