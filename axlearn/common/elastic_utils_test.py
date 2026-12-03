# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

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
from axlearn.common.evaler import GlobalMetricCalculator, PredictionOutputs, SpmdEvaler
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

    def plan_step_scaling(self, base_grad_accum_steps: int = 0, *, num_devices: int, scale: bool):
        del scale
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

        def _evaler(chunked: bool, spec: Optional[dict] = None):
            return types.SimpleNamespace(
                _elastic_chunked_input=chunked,
                input=types.SimpleNamespace(element_spec=mock.Mock(return_value=spec)),
            )

        x = jax.ShapeDtypeStruct((2, 3), np.float32)
        maskable = _evaler(True, {"x": x, "target_labels": jax.ShapeDtypeStruct((2,), np.int32)})
        live_targets = _evaler(True, {"x": x, "live_targets": jax.ShapeDtypeStruct((2,), bool)})
        unsigned = _evaler(True, {"x": x, "target_labels": jax.ShapeDtypeStruct((2,), np.uint32)})
        unmaskable = _evaler(True, {"x": x})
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
            self.assertIsNone(elastic_utils.eval_skip_reason(_trainer(active), unmaskable))
        for active in (7, 6, 5, 3):
            self.assertIn("mask", elastic_utils.eval_skip_reason(_trainer(active), unmaskable))
            self.assertIn("mask", elastic_utils.eval_skip_reason(_trainer(active), unsigned))
        # element_spec() builds the eval dataset, so it is inspected at most once per evaler.
        self.assertEqual(unmaskable.input.element_spec.call_count, 1)
        maskable.input.element_spec.assert_called_once()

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
                )
            ),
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
        with mesh_8:
            full = list(elastic_utils.eval_batches(evaler, iter(raw_chunks)))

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

    def _trainer_cfg(
        self, tmp_dir: str, *, elastic: bool, per_slice: int, evalers: dict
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
            max_step=2,
        )

    def _run_evals(self, trainer: SpmdTrainer, names: set[str], step: int) -> dict:
        with trainer.mesh():
            trainer.init(jax.random.PRNGKey(0))
            trainer._step = step
            return trainer._run_eval(force_runs=names)

    def _assert_same_summary(self, actual, expected, key: str = "loss"):
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(float(actual[key].mean), float(expected[key].mean), places=5)
        self.assertEqual(float(actual[key].weight), float(expected[key].weight))

    def test_spmd_trainer_degraded_eval_matches_non_elastic_baseline(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        global_batch = len(devices)
        # Neither the full-slice global batch nor the per-slice batch divides the eval set.
        num_examples = 2 * global_batch + 3 * per_slice + 1

        def _evalers():
            return dict(
                eval_lm=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(num_examples=num_examples, global_batch_size=global_batch)
                ),
                eval_unmaskable=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(
                        num_examples=num_examples,
                        global_batch_size=global_batch,
                        with_target_labels=False,
                    )
                ),
                eval_legacy=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(
                        num_examples=num_examples,
                        global_batch_size=global_batch,
                        use_legacy_dispatcher=True,
                    )
                ),
            )

        names = set(_evalers())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(tmp_dir, elastic=False, per_slice=per_slice, evalers=_evalers())
            expected = self._run_evals(cfg.instantiate(parent=None), names, step=1)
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
            cfg = self._trainer_cfg(tmp_dir, elastic=True, per_slice=per_slice, evalers=_evalers())
            # Degraded cold start on 7/8 slices.
            with mock.patch.object(trainer_mod.elastic_manager, "Manager", return_value=fake_mgr):
                trainer: SpmdTrainer = cfg.instantiate(parent=None)
            self.assertEqual(trainer._mesh.size, 7 * per_slice)
            self.assertTrue(trainer._evalers["eval_lm"]._elastic_chunked_input)
            self.assertTrue(trainer._evalers["eval_unmaskable"]._elastic_chunked_input)
            self.assertFalse(trainer._evalers["eval_legacy"]._elastic_chunked_input)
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
                        fake_mgr.active_slice_indices = frozenset(active)
                        elastic_utils.reconfigure_mesh(trainer, fake_mgr.active_devices)
                    self.assertEqual(trainer._mesh.size, len(active) * per_slice)
                    actual = self._run_evals(trainer, names, step)
                    for name in names:
                        if name in runnable:
                            self._assert_same_summary(actual[name], expected[name])
                        else:
                            self.assertIsNone(actual[name])

            # _run_eval runs every step: unchanged skip states are not logged again.
            with mock.patch.object(trainer_mod.logging, "warning") as mock_warning:
                actual = self._run_evals(trainer, names, len(schedule) + 1)
            self.assertIsNone(actual["eval_unmaskable"])
            self.assertFalse(
                [c for c in mock_warning.call_args_list if "Skipping evaler" in str(c.args[0])]
            )
            self.assertIn("mask", trainer._eval_skip_reasons["eval_unmaskable"])
            self.assertIn("unchunked", trainer._eval_skip_reasons["eval_legacy"])
            self.assertIsNone(trainer._eval_skip_reasons.get("eval_lm"))

    def test_spmd_trainer_global_metric_calculator_degraded_eval(self):
        devices = jax.devices()
        if len(devices) < 8 or len(devices) % 8 != 0:
            self.skipTest(f"Requires a multiple of 8 devices, got {len(devices)}.")
        per_slice = len(devices) // 8
        global_batch = len(devices)
        num_examples = global_batch + 2 * per_slice + 1

        def _evalers():
            return dict(
                eval_global=SpmdEvaler.default_config().set(
                    input=_tf_eval_input(num_examples=num_examples, global_batch_size=global_batch),
                    metric_calculator=_DummyGlobalMetricCalculator.default_config(),
                )
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(tmp_dir, elastic=False, per_slice=per_slice, evalers=_evalers())
            expected = self._run_evals(cfg.instantiate(parent=None), {"eval_global"}, step=1)

        slice_to_devices = {i: devices[i * per_slice : (i + 1) * per_slice] for i in range(8)}
        fake_mgr = _FakeElasticManager(slice_to_devices, active=set(range(7)))
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = self._trainer_cfg(tmp_dir, elastic=True, per_slice=per_slice, evalers=_evalers())
            with mock.patch.object(trainer_mod.elastic_manager, "Manager", return_value=fake_mgr):
                trainer: SpmdTrainer = cfg.instantiate(parent=None)
            for step, active in enumerate((range(7), range(8)), start=1):
                with self.subTest(active=list(active)):
                    if step > 1:
                        fake_mgr.active_slice_indices = frozenset(active)
                        elastic_utils.reconfigure_mesh(trainer, fake_mgr.active_devices)
                    actual = self._run_evals(trainer, {"eval_global"}, step)
                    self._assert_same_summary(
                        actual["eval_global"], expected["eval_global"], key="global_loss"
                    )


if __name__ == "__main__":
    absltest.main()
