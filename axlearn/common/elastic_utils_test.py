# Copyright © 2025 Apple Inc.

"""Tests elastic_utils."""

import contextlib
import types
from unittest import mock

import jax
import numpy as np
from absl.testing import absltest
from pathwaysutils.elastic import manager as pathways_manager

from axlearn.common import elastic_utils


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

    def test_configure_trainer_sets_max_batch_multiplier(self):
        cfg = types.SimpleNamespace(
            elastic_enabled=False,
            elastic_min_slice_count=-1,
            elastic_scale_grad_accumulation=True,
            elastic_max_batch_multiplier=1,
            checkpointer=types.SimpleNamespace(skip_uncommitted_checkpoint=True),
        )
        fv = types.SimpleNamespace(
            elastic_min_slice_count=4,
            elastic_scale_grad_accumulation=False,
            elastic_backup_kind="checkpoint",
        )
        elastic_utils.configure_trainer(cfg, fv)
        self.assertTrue(cfg.elastic_enabled)
        self.assertEqual(cfg.elastic_min_slice_count, 4)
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

        # Opt-in auto (=0, negative, or None): omits max_batch_multiplier so manager uses HBM.
        for auto_val in (0, -1, None):
            mgr.plan_step_scaling.reset_mock()
            mgr.plan_step_scaling.return_value = (2, 0, 2)
            b, n = elastic_utils.reconfigure_mesh(_make_trainer(auto_val, mgr), live)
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

    def _make_real_manager(self, total_slices: int, active_slices: int) -> pathways_manager.Manager:
        dev = jax.devices()[0]
        mgr = object.__new__(pathways_manager.Manager)
        mgr.slice_to_devices = {i: [dev] for i in range(total_slices)}
        mgr.all_slice_indices = frozenset(range(total_slices))
        mgr._active_slice_indices = frozenset(range(active_slices))
        mgr.inactive_slice_indices = mgr.all_slice_indices - mgr._active_slice_indices
        mgr.available_inactive_slices = frozenset()
        return mgr

    def test_reconfigure_mesh_degraded_cold_start_respects_manager_default(self):
        dev = jax.devices()[0]
        live = np.array([dev]).reshape(1, 1)
        mgr = self._make_real_manager(total_slices=4, active_slices=1)

        cfg = types.SimpleNamespace(
            mesh_shape=(1, 1),
            mesh_axis_names=("data", "fsdp"),
            elastic_scale_grad_accumulation=True,
            elastic_max_batch_multiplier=4,
            learner=types.SimpleNamespace(forward_fn_transformation=types.SimpleNamespace(steps=0)),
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

        # Before record_baseline_memory() sets _max_batch_multiplier, Manager defaults to 1.
        # Even with elastic_max_batch_multiplier=4, degraded cold start must stay at batch=1x.
        b, n = elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual((b, n), (1, 4))

        # Once baseline memory raises _max_batch_multiplier to 2, max_b=4 allows 2x.
        mgr._max_batch_multiplier = 2
        b, n = elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual((b, n), (2, 2))

        # Default (=1) still forces pure GA even after baseline raises _max_batch_multiplier.
        cfg.elastic_max_batch_multiplier = 1
        b, n = elastic_utils.reconfigure_mesh(trainer, live)
        self.assertEqual((b, n), (1, 4))

    def test_aot_compile_clamps_backoff_cap(self):
        dev = jax.devices()[0]
        full_devs = np.array([dev]).reshape(1, 1)

        def _make_trainer(max_b: int, mgr: pathways_manager.Manager, compile_fn):
            cfg = types.SimpleNamespace(
                mesh_shape=(1, 1),
                mesh_axis_names=("data", "fsdp"),
                elastic_min_slice_count=1,
                elastic_scale_grad_accumulation=True,
                elastic_max_batch_multiplier=max_b,
                cache_compiled_train_step=True,
                learner=types.SimpleNamespace(
                    forward_fn_transformation=types.SimpleNamespace(steps=0)
                ),
            )
            return types.SimpleNamespace(
                config=cfg,
                _config=cfg,
                _elastic_manager=mgr,
                _mesh=jax.sharding.Mesh(full_devs, ("data", "fsdp")),
                _chunked_input=True,
                _trainer_state_specs={},
                _compiled_train_steps={},
                learner=types.SimpleNamespace(_forward_fn_transformation=None),
                _pjit_train_step=mock.MagicMock(return_value="pjit_step"),
                _get_compiled_train_step_fn=compile_fn,
                _step_log=mock.MagicMock(),
                mesh=contextlib.nullcontext,
            )

        # Case 1: max_b=1 with baseline=4 must not retry 4x when degraded AOT hits HBM OOM.
        mgr = self._make_real_manager(total_slices=4, active_slices=2)
        calls: list[int] = []

        def _compile_oom():
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                mgr._max_batch_multiplier = 4
                return "full"
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: CompileTimeHbmOom")

        trainer = _make_trainer(1, mgr, _compile_oom)
        with self.assertRaises(jax.errors.JaxRuntimeError):
            elastic_utils.aot_compile(trainer)
        self.assertEqual(len(calls), 2)  # 1 full + 1 degraded attempt (no 4x duplicate OOM retries)
        self.assertEqual(mgr._max_batch_multiplier, 1)
        self.assertEqual(mgr._slice_batch_caps, {1: 1})

        # Case 2: max_b=2 with baseline=4 tries 2x once, then backs off to 1x (not 4->3->2->1).
        mgr2 = self._make_real_manager(total_slices=4, active_slices=2)
        seen_plans: list[tuple[int, int]] = []
        step_idx = 0

        def _compile_backoff():
            nonlocal step_idx
            step_idx += 1
            if step_idx == 1:
                mgr2._max_batch_multiplier = 4
                return "full"
            cap_now = mgr2._slice_batch_caps[1]
            seen_plans.append((cap_now, trainer2._elastic_chunks))
            if cap_now >= 2:
                raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: CompileTimeHbmOom")
            return "degraded_1x"

        trainer2 = _make_trainer(2, mgr2, _compile_backoff)
        elastic_utils.aot_compile(trainer2)
        self.assertEqual(seen_plans, [(2, 4), (1, 4)])
        self.assertEqual(mgr2._max_batch_multiplier, 2)
        self.assertEqual(mgr2._slice_batch_caps, {1: 1})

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
            learner=types.SimpleNamespace(forward_fn_transformation=types.SimpleNamespace(steps=0)),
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


if __name__ == "__main__":
    absltest.main()
