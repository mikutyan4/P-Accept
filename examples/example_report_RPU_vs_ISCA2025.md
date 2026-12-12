# P-Accept Evaluation Report: RPU – A Reasoning Processing Unit

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.104` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Borderline Reject**  |  $P(\text{Accept}) = \mathbf{17.7\%}$ *(90% CI: [7.8%, 38.8%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{19.8\%}$

```text
[ Reject ] ── [ ★ BORDERLINE REJECT ★ ] ── [ Borderline Accept ] ── [ Accept ] ── [ Strong Accept ]
```

> **Takeaway:** Below the typical accepted-peer bar; targeted experiments or stronger technical justification are needed to cross the cutoff.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **17.7%** *(90% CI: 7.8%–38.8%)* | **0.94×** the ISCA base rate (18.9%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **19.8%** *(90% CI: 11.4%–35.1%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Borderline Reject** (`-0.08` log-odds lift) | Cutoffs at ISCA: Rej `<9%` · B-Rej `<21%` · B-Acc `<41%` · Acc `<58%` · Strong `≥58%` & Stage 2 `>50%` |
| **Target Venue** | **ISCA** ($\pi_v = 18.9\%$ · review noise $v=2.00, m=5.0$ ($\gamma_v=1.125$)) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.3-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `17.0%` · Direct Pairwise `19.1%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted ISCA Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **30.0%** | `████░░░░░░░░` | 8.00 | Near cutoff (below median) |
| **Experiments** | **16.7%** | `██░░░░░░░░░░` | 9.33 | Needs strengthening |
| **Clarity** | **50.0%** | `██████░░░░░░` | 6.00 | Above accepted median |
| **Veto Resistance** | **30.0%** | `████░░░░░░░░` | 8.00 | Near cutoff (below median) |
| **Overall** | **60.0%** | `███████░░░░░` | 5.00 | Above accepted median |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `-0.298`
- **Cohort-Anchored Relative Score Z-Score:** `+0.51` (candidate `6.17` vs. ref mean `5.26`)
- **Permutation Stability ($\sigma_{perm}$):** `0.100`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2 / 3 wins** (`67%`, mean dominance margin `+0.50` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ISCA-2025-053_H2_LLM_Hardware_Dataflow_Co_Exploration_for_Heterogeneous_Hybrid_Bondi` | **LOSS** | `-1.5` | Paper_A offers the more ambitious architectural breakthrough, but its inconsistent memory economics and insufficiently substantiated bandwidth assumptions weaken the foundation of its extraordinary system-level claims. Paper_B wins narrowly because its controlled comparisons establish a credible, independently useful contribution even after discounting the headline hardware advantage. |
| `ISCA-2025-088_Oaken_Fast_and_Efficient_LLM_Serving_with_Online_Offline_Hybrid_KV_Cac` | **WIN** | `+1.0` | Paper_A narrowly wins because its coordinated redesign of memory capacity, bandwidth provisioning, and distributed execution offers a more consequential architectural contribution, with ablations supporting benefits beyond the disputed cost arithmetic. Paper_B provides stronger implementation evidence, but its narrower novelty and workload-dependent gains give it a lower research ceiling. |
| `ISCA-2025-002_AMALI_An_Analytical_Model_for_Accurately_Modeling_LLM_Inference_on_Mod` | **WIN** | `+2.0` | Paper A offers a substantially more original architectural contribution with a coherent connection between memory organization, power allocation, and distributed execution. Its numerical inconsistencies and physical feasibility uncertainties warrant substantial scrutiny, but the supplied evidence does not establish that its central architectural insight is broken, whereas Paper B's experimentally grounded improvements remain narrower and partly dependent on questionable stall attribution. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`weak`):** A senior PC member could advocate for the unusually ambitious memory-system co-design and its potentially important implications for interactive inference. The unresolved feasibility and quantitative consistency issues make a confident Accept recommendation difficult and preclude a Best Paper case.
- **Veto Risk / Fatal Flaw Audit (`major`):** The principal veto is that the extraordinary system-level gains depend on an unverified custom DRAM design sustaining its assumed bandwidth, energy, and cost simultaneously. Calibration against one conventional HBM3e energy point does not validate those properties after substantial structural changes.

### Where Your Draft Beats Accepted Peers
- Figure 5 exposes a meaningful architectural tradeoff between capacity, energy, and cost, identifying a concrete 768 MB, 256 GB/s memory candidate at a projected 1.45 pJ/bit.
- Figures 6–8 connect package organization, per-core dataflow, programmable synchronization, and actual simulated execution traces, including approximately 6 MB of prefetch buffering per CU at batch 32.
- Figures 9–10 extend the memory design into workload-dependent system provisioning, covering batch sizes 1–32 and sequence lengths 8K–128K and explicitly exposing a 50.7× latency penalty at the largest combination.
- The strong-scaling study identifies activation broadcasting as an eventual bottleneck and distinguishes model-dependent performance optima, including 204 CUs for Llama3-70B and 428 CUs for Llama3-405B.

### Highest-Leverage Gaps & Revision Priorities
1. HBM-CO feasibility is the dominant unresolved issue. No detailed DRAM timing evaluation, physical implementation, or independent validation establishes sustained bandwidth after removing bank-level parallelism or confirms the projected energy and manufacturing costs.
2. Figure 6 leaves a potential factor-of-two compute-throughput discrepancy unresolved. Four 8×8 MAC arrays produce 512 operations per cycle per core, requiring approximately 2 GHz to support the claimed 1 TFLOP/s, while the disclosed bus timing is 1 GHz.
3. The simulator's claimed agreement with RTL lacks numerical error distributions or representative validation tables. Extrapolation to hundreds of CUs relies on optimistic communication and packaging assumptions without adequate sensitivity analysis.
4. The headline comparisons mix measured GPU workloads, published H200 results, projected RPU configurations, and different cost reference systems. The manuscript does not substantiate the 18.6× 405B throughput claim with a clearly matched experiment or establish competitive superiority against the specialized accelerators discussed in related work.

### Blind Comparative Standing Notes
1. Exceptional architectural ambition places this near the cohort median because its extraordinary projected gains depend on unverified DRAM behavior, inconsistent compute provisioning, and speculative system-scale feasibility.
2. Upper-middle tier because substantial memory-system innovation offers exceptional potential, but unverified DRAM feasibility and contradictory compute accounting compromise the headline projections.
3. Ambitious memory and compute co-design offers substantial scientific upside, but speculative DRAM feasibility and unresolved compute accounting weaken the extraordinary projected gains.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Hybe: GPU-NPU Hybrid System for Efficient LLM Inference with Million-Token Context Window | 13 | `0.103` | Local PDF |
| 2 | EOD: Enabling Low Latency GNN Inference via Near-Memory Concatenate Aggregation | 15 | `0.125` | Local PDF |
| 3 | AiF: Accelerating On-Device LLM Inference Using In-Flash Processing | 15 | `0.119` | Local PDF |
| 4 | H2-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference | 17 | `0.143` | Local PDF |
| 5 | Evaluating Ruche Networks: Physically Scalable, Cost-Effective, Bandwidth-Flexible NoCs | 14 | `0.085` | Local PDF |
| 6 | LIA: A Single-GPU LLM Inference Acceleration with Cooperative AMX-Enabled CPU-GPU Computation and CXL Offloading | 15 | `0.092` | Local PDF |
| 7 | CORD: Low-Latency, Bandwidth-Efficient and Scalable Release Consistency via Directory Ordering | 16 | `0.101` | Local PDF |
| 8 | AMALI: An Analytical Model for Accurately Modeling LLM Inference on Modern GPUs | 14 | `0.084` | Local PDF |
| 9 | Oaken: Fast and Efficient LLM Serving with Online-Offline Hybrid KV Cache Quantization | 16 | `0.083` | Local PDF |
| 10 | UGPU: Dynamically Constructing Unbalanced GPUs for Enhanced Resource Efficiency | 14 | `0.099` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
