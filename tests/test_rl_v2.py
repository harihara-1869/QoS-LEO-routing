"""Unit and Gate A learning sanity tests for NS-CRPO v2 components."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import torch

from packet_backend.build import ROOT, build_engine
from packet_backend.controller import validate_routes
from packet_backend.learning.action_distributions import LatentTanhGaussian, MaskedCategorical
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.graph_encoder import (
    COMPACT_FEAT_DIM,
    DEFAULT_FACTOR_BASELINES,
    GraphFeatureBuilder,
    NeuroSymbolicFactorDecoder,
    map_latent_to_factors,
)
from packet_backend.learning.graph_models import (
    CompactActorCritic,
    CorrectedMLPActorCritic,
    GNNActorCritic,
    collate_graph_batch,
)
from packet_backend.learning.policy_adapter import LearnedPolicy
from packet_backend.learning.ppo_lagrangian import PPOConfig, PPOLagrangianTrainerV2
from packet_backend.learning.registry import CheckpointRegistry
from packet_backend.learning.rollout_buffer import RolloutBufferV2
from packet_backend.learning.simpler_rl import LinearQPolicy


class TestActionDistributionsAndGAE(unittest.TestCase):
    def test_latent_tanh_gaussian_ratio_one_and_finite_grads(self):
        mean = torch.tensor([[0.0, 2.5, -3.0]], requires_grad=True)
        log_std = torch.tensor([[-1.5, -0.5, 0.2]], requires_grad=True)
        dist = LatentTanhGaussian(mean, log_std)
        z, u, old_lp = dist.sample(deterministic=False)
        self.assertTrue(torch.all(u.abs() <= 1.0))

        # Evaluate at extreme latent too
        z_ext = torch.tensor([[5.0, -5.0, 0.0]])
        lp1, ent1 = dist.evaluate(z_ext)
        lp2, _ = LatentTanhGaussian(mean, log_std).evaluate(z_ext)
        ratio = torch.exp(lp1 - lp2.detach())
        self.assertAlmostEqual(float(ratio.item()), 1.0, places=6)

        loss = -lp1.mean() - 0.01 * ent1.mean()
        loss.backward()
        self.assertTrue(torch.isfinite(mean.grad).all())
        self.assertTrue(torch.isfinite(log_std.grad).all())

    def test_rollout_buffer_gae_truncation_terminal_and_worker_isolation(self):
        buf = RolloutBufferV2()
        # Worker 0, Episode 0: 2 steps, truncated at step 1 with next_v = 10.0
        buf.add(obs=np.zeros(4), latent=np.zeros(2), log_prob=0.0, reward=1.0, cost_ctrl=0.0, cost_rt=0.0, cost_bulk=0.0,
                dt=0.05, terminated=False, truncated=False, v_primal=2.0, v_ctrl=0.0, v_rt=0.0, v_bulk=0.0,
                next_v_primal=3.0, next_v_ctrl=0.0, next_v_rt=0.0, next_v_bulk=0.0, episode_id=0, worker_id=0)
        buf.add(obs=np.zeros(4), latent=np.zeros(2), log_prob=0.0, reward=1.0, cost_ctrl=0.0, cost_rt=0.0, cost_bulk=0.0,
                dt=0.05, terminated=False, truncated=True, v_primal=3.0, v_ctrl=0.0, v_rt=0.0, v_bulk=0.0,
                next_v_primal=10.0, next_v_ctrl=0.0, next_v_rt=0.0, next_v_bulk=0.0, episode_id=0, worker_id=0)
        # Worker 1, Episode 0: 1 step, true terminal -> next_v must be 0.0
        buf.add(obs=np.zeros(4), latent=np.zeros(2), log_prob=0.0, reward=5.0, cost_ctrl=0.0, cost_rt=0.0, cost_bulk=0.0,
                dt=0.10, terminated=True, truncated=False, v_primal=2.0, v_ctrl=0.0, v_rt=0.0, v_bulk=0.0,
                next_v_primal=99.0, next_v_ctrl=0.0, next_v_rt=0.0, next_v_bulk=0.0, episode_id=0, worker_id=1)

        adv, ret = buf.compute_gae_for_stream(buf.rewards, buf.values_primal, buf.next_values_primal,
                                              gamma_ref=0.9, gae_lambda=0.5, ref_dt=0.05)
        # Step 1 (truncated): delta = 1 + 0.9*10 - 3 = 7.0
        self.assertAlmostEqual(float(adv[1]), 7.0, places=5)
        # Step 0: delta = 1 + 0.9*3 - 2 = 1.7; gae = 1.7 + 0.9*0.5*7.0 = 4.85
        self.assertAlmostEqual(float(adv[0]), 4.85, places=5)
        # Step 2 (terminated): delta = 5 + 0 - 2 = 3.0 (ignores next_v=99.0)
        self.assertAlmostEqual(float(adv[2]), 3.0, places=5)


class TestGraphModelsAndDecoder(unittest.TestCase):
    def _sample_obs(self):
        return {
            "time_s": 0.1,
            "nodes": ["S0", "S1", "S2", "G0"],
            "destinations": [3],
            "non_transit_nodes": [3],
            "mtu_bytes": 1500,
            "qos": {"weights": {"CONTROL": 4, "REALTIME": 2, "BULK": 1}},
            "links": [
                {"id": 0, "a": 0, "b": 1, "capacity_bps": 10_000_000, "delay_s": 0.01, "queue_packets": 40},
                {"id": 1, "a": 1, "b": 3, "capacity_bps": 2_000_000, "delay_s": 0.01, "queue_packets": 40},
                {"id": 2, "a": 0, "b": 2, "capacity_bps": 10_000_000, "delay_s": 0.02, "queue_packets": 40},
                {"id": 3, "a": 2, "b": 3, "capacity_bps": 2_000_000, "delay_s": 0.01, "queue_packets": 40},
            ],
            "queues": [
                {"link_id": lid, "direction": d, "packets": 0, "bytes": 0,
                 "classes": {c: {"packets": 0, "bytes": 0, "arrived_bytes": 0, "served_bytes": 0, "rejected_bytes": 0}
                             for c in ("CONTROL", "REALTIME", "BULK")}}
                for lid in range(4) for d in (0, 1)
            ],
            "active_flows": [
                {"id": 1, "src": 0, "dst": 3, "class_id": 0, "flow_type": "CONTROL", "protocol": "udp", "size": 128, "deadline_s": 0.05, "min_goodput_bps": None}
            ],
            "flow_telemetry": {
                1: {"flow_id": 1, "class_id": 0, "active": True, "udp_generated": 5, "udp_delivered": 5, "udp_dropped": 0,
                    "udp_in_flight": 0, "udp_delivered_bytes": 640, "on_time": 5, "late": 0, "deadline_dropped": 0,
                    "deadline_expired": 0, "overdue_in_flight": 0, "pending_not_due": 0, "tcp_accepted_bytes": 0,
                    "tcp_delivered_bytes": 0, "tcp_retransmissions": 0}
            },
        }

    def test_zero_latent_maps_to_exact_baseline_and_gnn_gradients(self):
        factors = map_latent_to_factors(np.zeros(18, dtype=np.float32))
        np.testing.assert_allclose(factors, DEFAULT_FACTOR_BASELINES, atol=1e-6)

        obs = self._sample_obs()
        builder = GraphFeatureBuilder()
        g = builder.build(obs)
        decoder = NeuroSymbolicFactorDecoder()
        routes = decoder.decode(obs, factors)
        validate_routes(routes, obs, require_demands=True)

        # Test empty edges/flows & GNN actor+critic gradients
        empty_obs = deepcopy(obs)
        empty_obs["links"] = []
        empty_obs["queues"] = []
        empty_obs["active_flows"] = []
        g_empty = GraphFeatureBuilder().build(empty_obs)

        gnn = GNNActorCritic(hidden_dim=32, num_layers=3)
        batch = collate_graph_batch([g, g_empty])
        lp, ent, vp, vc, vr, vb = gnn.evaluate(batch, torch.zeros(2, 18))
        loss = -lp.mean() + (vp + vc + vr + vb).mean() - 0.01 * ent.mean()
        loss.backward()
        self.assertIsNotNone(gnn.node_enc[0].weight.grad)
        self.assertTrue(torch.isfinite(gnn.node_enc[0].weight.grad).all())
        self.assertIsNotNone(gnn.critic_primal[0].weight.grad)
        self.assertIsNotNone(gnn.actor_mean.weight.grad)


class TestLinearQAndGateALearning(unittest.TestCase):
    def test_linear_q_learns_known_mdp_and_round_trips(self):
        lq = LinearQPolicy(state_dim=2, num_actions=3, lr=0.2, gamma=0.9, epsilon=0.3, seed=7)
        # Action 2 gives reward +10, others give 0
        s = np.array([1.0, 0.5], dtype=np.float32)
        for _ in range(150):
            a = lq.select_action(s, deterministic=False)
            r = 10.0 if a == 2 else 0.0
            lq.td_update(s, a, r, s, terminated=True)
        self.assertEqual(lq.select_action(s, deterministic=True), 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lq.json"
            lq.save(p)
            lq2 = LinearQPolicy(weight_file=p)
            self.assertEqual(lq2.select_action(s, deterministic=True), 2)

    def test_ppo_lagrangian_learns_constrained_bandit(self):
        torch.manual_seed(0)
        np.random.seed(0)
        model = CompactActorCritic(state_dim=4, action_dim=18, hidden_dim=32, init_std=0.4)
        trainer = PPOLagrangianTrainerV2(
            model,
            obs_mode="compact",
            config=PPOConfig(
                actor_lr=3e-3,
                critic_lr=5e-3,
                dual_lr=0.5,
                ppo_epochs=4,
                minibatch_size=32,
                target_rt_miss=0.05,
                init_mu=0.5,
                enable_constraints=True,
            ),
        )
        # Optimal u[0] > 0 gives high reward, while u[1] < 0 avoids RT cost
        s = np.array([1.0, 0.0, 0.5, -0.5], dtype=np.float32)
        init_mean_0 = float(model.actor_mean(model.backbone(torch.from_numpy(s).unsqueeze(0)))[0, 0].item())
        for _ in range(15):
            for ep in range(16):
                z, u, lp, vp, vc, vr, vb = trainer.act(s, deterministic=False)
                reward = 2.0 * float(u[0]) - 0.5 * float(u[1] ** 2)
                rt_viol = 1.0 if u[1] > 0.2 else 0.0
                trainer.buffer.add(
                    obs=s, latent=z, log_prob=lp, reward=reward,
                    cost_ctrl=0.0, cost_rt=(rt_viol - 0.05), cost_bulk=0.0,
                    dt=0.05, terminated=True, truncated=False,
                    v_primal=vp, v_ctrl=vc, v_rt=vr, v_bulk=vb,
                    next_v_primal=0.0, next_v_ctrl=0.0, next_v_rt=0.0, next_v_bulk=0.0,
                    episode_id=ep, worker_id=0, rt_violations=rt_viol, rt_resolved=1.0,
                )
            trainer.train_step()
        _, u_det, *_ = trainer.act(s, deterministic=True)
        self.assertGreater(float(u_det[0]), init_mean_0 + 0.15)

    def test_infeasible_control_constraint_respects_mu_cap(self):
        model = CompactActorCritic(state_dim=4, action_dim=18, hidden_dim=32, init_std=0.2)
        trainer = PPOLagrangianTrainerV2(
            model,
            obs_mode="compact",
            config=PPOConfig(
                dual_lr=5.0,
                target_ctrl_miss=0.0,
                init_mu=0.5,
                mu_cap=10.0,
                enable_constraints=True,
                ppo_epochs=1,
                minibatch_size=8,
            ),
        )
        s = np.ones(4, dtype=np.float32)
        for upd in range(5):
            for ep in range(8):
                z, u, lp, vp, vc, vr, vb = trainer.act(s, deterministic=False)
                trainer.buffer.add(
                    obs=s, latent=z, log_prob=lp, reward=1.0,
                    cost_ctrl=1.0, cost_rt=0.0, cost_bulk=0.0,
                    dt=0.05, terminated=True, truncated=False,
                    v_primal=vp, v_ctrl=vc, v_rt=vr, v_bulk=vb,
                    next_v_primal=0.0, next_v_ctrl=0.0, next_v_rt=0.0, next_v_bulk=0.0,
                    episode_id=ep, worker_id=0, ctrl_violations=10.0, ctrl_resolved=10.0,
                )
            stats = trainer.train_step()
        self.assertEqual(stats["mu_control"], 10.0)
        self.assertEqual(stats["mu_saturated"], 1.0)


@unittest.skipUnless(
    shutil.which("g++") and Path(os.environ.get("LEO_NS3_PYTHON", str(ROOT / ".venv-ns3/bin/python"))).exists(),
    "Install requirements/ns3.txt in .venv-ns3 and g++ to run ns-3 env integration tests",
)
class TestRealNs3EnvV2(unittest.TestCase):
    def test_env_v2_terminal_feedback_and_checkpoint_round_trip(self):
        cfg = {
            "schema_version": 1,
            "duration_s": 0.4,
            "seed": 7,
            "control_interval_s": 0.1,
            "network": {"capacity_bps": 2_000_000, "queue_packets": 30, "mtu_bytes": 1500, "ttl": 32},
            "qos": {},
            "prediction": {},
            "topology": {
                "nodes": ["s0", "s1", "s2", "d0"],
                "snapshots": [{"time_s": 0.0, "links": [
                    {"a": "s0", "b": "s1", "delay_s": 0.005},
                    {"a": "s1", "b": "d0", "delay_s": 0.005},
                    {"a": "s0", "b": "s2", "delay_s": 0.020},
                    {"a": "s2", "b": "d0", "delay_s": 0.020},
                ]}],
            },
            "flows": [
                {"flow_id": 1, "flow_type": "BULK", "protocol": "udp", "src": "s0", "dst": "d0",
                 "start_time": 0.05, "end_time": 0.35, "packet_size_bytes": 1000, "data_rate_bps": 500_000}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = SatelliteRoutingEnv(cfg, tmp_path / "env", obs_mode="compact")
            obs, _ = env.reset(seed=7)
            self.assertEqual(obs.shape, (COMPACT_FEAT_DIM,))
            done = False
            steps = 0
            total_bulk = 0.0
            while not done:
                obs, reward, costs, term, trunc, info = env.step(np.zeros(18, dtype=np.float32))
                done = term or trunc
                steps += 1
                total_bulk += info["reward_terms"]["delta_bulk_bytes"]
            self.assertEqual(steps, 4)
            self.assertTrue(info["terminal_interval"])
            self.assertGreater(total_bulk, 0.0)

            # Save v2 checkpoint and run LearnedPolicy
            model = CompactActorCritic(state_dim=COMPACT_FEAT_DIM, hidden_dim=32)
            trainer = PPOLagrangianTrainerV2(model, obs_mode="compact")
            ckpt = trainer.save_checkpoint(
                tmp_path / "compact.pt",
                architecture="CompactActorCritic",
                model_type="compact",
                state_dim=COMPACT_FEAT_DIM,
                hidden_dim=32,
                factor_baselines=DEFAULT_FACTOR_BASELINES,
            )
            policy = LearnedPolicy(ckpt, strict=True)
            policy.reset()
            self.assertEqual(policy.model_type, "compact")

    def test_hybrid_edf_drr_prioritizes_control_without_bulk_starvation(self):
        from experiments.run import run
        cfg = {
            "schema_version": 1,
            "duration_s": 1.0,
            "seed": 7,
            "network": {"capacity_bps": 1_000_000, "queue_packets": 30, "mtu_bytes": 1500, "ttl": 32},
            "qos": {"scheduler": "hybrid_edf_drr"},
            "topology": {
                "nodes": ["a", "b"],
                "snapshots": [{"time_s": 0.0, "links": [{"a": "a", "b": "b", "delay_s": 0.005}]}],
            },
            "flows": [
                {"flow_id": 1, "flow_type": "BULK", "protocol": "udp", "src": "a", "dst": "b",
                 "start_time": 0.0, "end_time": 0.8, "packet_size_bytes": 1200, "data_rate_bps": 900_000},
                {"flow_id": 2, "flow_type": "CONTROL", "protocol": "udp", "src": "a", "dst": "b",
                 "start_time": 0.1, "end_time": 0.8, "packet_size_bytes": 128, "data_rate_bps": 200_000},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = run(cfg, Path(tmp) / "edf", policy="propagation")
            ctrl = res["qos"]["classes"]["CONTROL"]
            bulk = res["qos"]["classes"]["BULK"]
            self.assertEqual(ctrl["on_time_count"], ctrl["udp_generated"])
            self.assertGreater(bulk["goodput_bps"], 400_000)
            self.assertEqual(res["qos"]["bulk_service"]["starvation_intervals"], [])
