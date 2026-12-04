"""Parallel synchronous multi-worker wrapper for SatelliteRoutingEnv."""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from packet_backend.build import build_engine
from packet_backend.learning.env import SatelliteRoutingEnv


def _worker_loop(conn, worker_id: int, env_kwargs: dict) -> None:
    env = SatelliteRoutingEnv(**env_kwargs)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                seed, scenario_override = payload
                obs, info = env.reset(seed=seed, scenario_override=scenario_override)
                conn.send((obs, info))
            elif cmd == "step":
                res = env.step(payload)
                conn.send(res)
            elif cmd == "close":
                env.close()
                conn.send(None)
                break
    finally:
        env.close()


class VectorRoutingEnv:
    """Synchronous vectorized environment with isolated worker directories and prebuilt binary."""

    def __init__(
        self,
        num_workers: int,
        scenario_source: Path | str | dict,
        base_output_dir: Path | str,
        **env_kwargs,
    ):
        self.num_workers = max(1, int(num_workers))
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

        # Precompile engine once before spawning workers
        self.binary = build_engine()
        env_kwargs = {**env_kwargs, "binary": self.binary}

        if self.num_workers == 1:
            self._single = SatelliteRoutingEnv(
                scenario_source,
                self.base_output_dir / "worker_0",
                **env_kwargs,
            )
            self._conns = []
            self._procs = []
        else:
            self._single = None
            ctx = mp.get_context("spawn")
            self._conns = []
            self._procs = []
            for i in range(self.num_workers):
                parent_conn, child_conn = ctx.Pipe()
                w_kwargs = {
                    **env_kwargs,
                    "scenario_path": scenario_source,
                    "output_dir": self.base_output_dir / f"worker_{i}",
                }
                p = ctx.Process(target=_worker_loop, args=(child_conn, i, w_kwargs), daemon=True)
                p.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(p)

    def reset_at(self, worker_id: int, seed: int, scenario_override: dict | None = None) -> Tuple[Any, Dict[str, Any]]:
        if self._single is not None:
            return self._single.reset(seed=seed, scenario_override=scenario_override)
        self._conns[worker_id].send(("reset", (seed, scenario_override)))
        return self._conns[worker_id].recv()

    def step_all(self, actions: List[np.ndarray]) -> List[Tuple[Any, float, Dict[str, float], bool, bool, Dict[str, Any]]]:
        if self._single is not None:
            return [self._single.step(actions[0])]
        for conn, act in zip(self._conns, actions):
            conn.send(("step", act))
        return [conn.recv() for conn in self._conns]

    def close(self) -> None:
        if self._single is not None:
            self._single.close()
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.recv()
            except Exception:
                pass
            conn.close()
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        self._conns.clear()
        self._procs.clear()
