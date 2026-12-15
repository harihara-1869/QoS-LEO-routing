# Demonstrate AM-DDQN on a fresh overload mission

This guide creates one new overload workload from the same workload generator used by the Double-DQN training runs, but with a fresh seed. It does not add an evaluation case to the Studio preset list or modify a checked-in scenario.

## What this demonstrates

The deployed `models/am_ddqn/checkpoint.pt` is the protected V2.2 Double-DQN checkpoint. It does not replace the whole routing stack: it chooses the Realtime alternate-path share from **0%, 25%, 40%, 50%, or 75%** every 200 ms. Control and Bulk keep QoS Current routing. The original `hybrid_edf_drr` scheduler and the workload deadlines remain in effect.

Overload is the clearest use case because the training evidence found genuine multipath headroom there. On the two training overload scenarios, fixed 40% splitting raised Realtime on-time compliance from 29.75% to 58.71% and from 30.60% to 58.53%. On the five-scenario validation set, the protected learned checkpoint reached 59.27% Realtime on-time in overload and 77.94% pooled Realtime compliance, compared with 71.18% pooled for QoS Current. It traded away some PDR and Bulk goodput, so this is a focused Realtime improvement, not a claim that AM-DDQN wins every metric. See the [V2.2 training and comparison report](../../archive/runs/realtime_split_dqn_v22/FINAL_REPORT.md).

The mission below uses a new seed, so its exact results may differ. AM-DDQN should be allowed to choose its action from live observations; do not force a fixed split while demonstrating the learned policy.

## 1. Generate a fresh custom scenario

From the repository root in PowerShell, run:

```powershell
python -c "import json; from packet_backend.orbital_workloads import orbital_workload; json.dump(orbital_workload('overload', seed=6117, duration=5.0), open('dqn-demo-seed-6117.json', 'w', encoding='utf-8'), indent=2)"
```

This produces a five-second overload scenario with a new traffic-start jitter seed. It keeps the training workload's 10×20 Walker constellation, four gateways, link rates, queues, 50 ms routing updates, and class deadlines. The scenario is a local JSON file only; it is not registered as a UI preset.

## 2. Run the matched QoS Current baseline

1. Open **Constellation studio**.
2. Open **Advanced** and choose **Import JSON**. Select `dqn-demo-seed-6117.json`.
3. Do not choose **Save design**; that would add the custom case to saved designs.
4. Choose **Launch simulation** and name it `DQN demo 6117 · QoS Current`.
5. In **Routing policy**, select **Current-state QoS** and launch.
6. Wait for the run to complete and appear in **Run library**.

## 3. Run AM-DDQN on the identical scenario

1. Return to **Constellation studio** and import the same JSON file again. This reapplies exactly the same seed, flows and timing.
2. Launch a second mission named `DQN demo 6117 · AM-DDQN`.
3. In **Routing policy**, select **AM-DDQN · Adaptive Multipath Double DQN**. Confirm that the dialog identifies `models/am_ddqn/checkpoint.pt`, then launch.
4. Open the completed AM-DDQN mission. Its mission header reports the selected action and Realtime alternate/primary shares when the checkpoint diagnostics are available. In overload, look for the learned 40% alternate share; a new seed can lead to a different learned action.
5. Select both runs in **Run library** and choose **Compare runs**. Compare deadline compliance and packet counts on each mission page as well as delivery, latency and Bulk goodput in the comparison view.

## How to interpret the result

- The primary comparison is Realtime on-time compliance, including generated packets that were dropped or delivered late. Also check Realtime PDR so a higher on-time percentage is not mistaken for better delivery when fewer packets were delivered.
- Control routing is intentionally unchanged between QoS Current and AM-DDQN. Control compliance is therefore a safeguard to monitor, not the learned objective this model can directly improve.
- Bulk routing is also unchanged, but Realtime splitting can consume capacity on the alternate path and affect Bulk delivery/goodput. Record those trade-offs rather than assuming a gain.
- The action diagnostic shows that the learned policy is making a state-dependent routing decision. If it selects 0% on this seed, the agent judged splitting unhelpful for the observations it saw; do not edit the result or call that a fixed-split demonstration.
- A pair of five-second runs is a demonstration, not a statistical claim. For a robust comparison, repeat the pair with several new seeds and report every pair.

The UI startup screen is now an idle Mission Control page. It will show a saved replay only after you explicitly open one from the library, and it will launch a packet simulation only after you choose **Launch simulation**.
