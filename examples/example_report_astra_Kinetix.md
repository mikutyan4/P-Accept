# P-Accept Evaluation Report: Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.173` · Peer sources arXiv Preprint 10

## Adjusted P(accept) · 56.4%

Estimated chance with one review committee. First-stage estimate **68.1%**.

Experimental fit using 96 ICLR 2025 decisions, including 48 accepted controls. Other venues and years use the same fit. The adjusted estimate has yet to demonstrate better predictive accuracy than the original.

**Accepted-paper percentile 89 · Oral / award score 88.9/100 · 3W 0T 0L**

## Original merit and positioning

### **Strong Accept**  |  Original merit **93.8%**  |  Original committee estimate **77.3%**

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ ★ STRONG ACCEPT ★ ]
```

> **Takeaway:** Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **93.8%** *(90% CI: 85.2%–98.2%)* | **2.96×** the ICLR base rate (31.7%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **77.3%** *(90% CI: 67.7%–85.8%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Strong Accept** (`+3.48` log-odds lift) | Cutoffs at ICLR: Rej `<13%` · B-Rej `<27%` · B-Acc `<55%` · Acc `<82%` · Strong `≥82%` |
| **Target Venue** | **ICLR** ($\pi_v = 31.7\%$ · review noise $v=3.15, m=3.7$ ($\gamma_v=0.959$)) | Benchmarked against $K = 10$ accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `codex-cli:gpt-6.3-astra` | Strictly blind & offline (zero web search, automated leak audit passed) |
| **Signal Breakdown** | Listwise `96.9%` · Direct Pairwise `81.6%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted ICLR Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Methodology** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Experiments** | **73.3%** | `█████████░░░` | 3.67 | Above accepted median |
| **Clarity** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Veto Resistance** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |
| **Overall** | **100.0%** | `████████████` | 1.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.559`
- **Cohort-Anchored Relative Score Z-Score:** `+1.50` (candidate `7.60` vs. ref mean `5.08`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **3 / 3 wins** (`100%`, mean dominance margin `+2.00` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ICLR2025_twIPSx9qHn` | **WIN** | `+2.0` | Paper_A delivers a more substantial systems contribution that enables a broad class of previously difficult heterogeneous RL experiments, supported by meaningful transfer results despite limitations in its generalization claims. Paper_B demonstrates useful cross-embodiment transfer, but its integration of established techniques, dependence on hand-specific adapters, and baseline confounds make its advance narrower and less conclusive. |
| `ICLR2025_Ouu3HnIVBc` | **WIN** | `+2.0` | Paper_A delivers a technically consequential simulation capability and a broadly reusable experimental platform whose value survives narrower interpretations of its transfer results. Paper_B demonstrates promising adaptation, but its privileged experimental interface and limited causal identification procedure directly weaken its central claims of autonomous discovery and superior efficiency. |
| `ICLR2025_Dem5LyVk8R` | **WIN** | `+2.0` | Paper A delivers a substantial systems and benchmark contribution whose value survives conservative interpretation of its generalization results. Paper B offers a useful recursive estimator and promising empirical gains, but the gap between its constrained optimization procedure and its central global optimality and execution-safety claims materially undermines its theoretical contribution. |

## Standing against oral and award papers

Blind comparisons in both orders with `codex-cli:gpt-6.3-astra`. The two margins show the draft first and second. Positive values favor the draft. Opposite signs count as a tie. The score combines win credit and margins to estimate relative standing. Above Accept, the forecast limits how fast the probability rises. Even three wins can leave it below the first estimate.

| Peer | Tier | Draft first / second | Result | Mean margin |
| :--- | :--- | :---: | :---: | ---: |
| DeepLTL: Learning to Efficiently Satisfy Complex LTL Specifications for Multi-Task RL | oral | +1 / +1 | WIN | +1.0 |
| Advantage Alignment Algorithms | oral | +2 / +2 | WIN | +2.0 |
| Open-World Reinforcement Learning over Long Short-Term Imagination | oral | +2 / +2 | WIN | +2.0 |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior reviewer could credibly champion acceptance for the heterogeneous accelerator-parallel physics infrastructure, expressive benchmark and demonstrated cross-task transfer. The weak hardest-tier generalization, incomplete comparative evidence and unverified systems measurements preclude a Best Paper case.
- **Veto Risk / Fatal Flaw Audit (`major`):** The central generalist-learning claim substantially outruns the evidence because the hardest holdout distribution remains near random after 5 billion interactions, and the supplied evaluation lacks controlled comparisons establishing which components produce the observed transfer. This is a major limitation of the empirical claims, although the benchmark contribution remains independently valuable.

### Where Your Draft Beats Accepted Peers
- Jax2D enables substantially heterogeneous physics tasks to execute through a shared computation graph, addressing a concrete obstacle to accelerator-parallel multi-task reinforcement learning.
- The combination of procedural generation, four fundamental entity types, a unified objective and 74 handmade levels provides a useful experimental platform spanning locomotion, manipulation, navigation and planning.
- Figure 3 establishes meaningful zero-shot transfer on small and medium environments across five seeds, reaching approximately 75% and 32% solve rates respectively.
- Figures 5 and 6 provide compelling evidence that pretraining can improve target-task learning and occasionally overcome exploration failures that persist through 1 billion specialist-training interactions.

### Highest-Leverage Gaps & Revision Priorities
1. Large-environment zero-shot performance remains approximately 9% after 5 billion interactions, and handmade holdouts explicitly lie within the training distribution's support, sharply limiting claims of broad mechanical generalization.
2. The main evaluation provides no controlled decomposition of SFL versus domain randomization, graph-masked attention versus simpler entity policies, or dense shaping versus sparse rewards. The cited PLR and ACCEL results cannot be inspected in the supplied material.
3. The claimed 4× engine and 30× training speedups lack inspectable hardware configurations, matched simulation-fidelity measurements, absolute throughput and complete accounting of curriculum-generation overhead.
4. Fine-tuning comparisons omit the amortized cost of 5 billion pretraining interactions, and the most dramatic capability gains occur on only 2 of 74 levels, with Figure 6 relying on a single pretrained seed.

### Blind Comparative Standing Notes
1. The strongest submission delivers independently valuable heterogeneous physics infrastructure and convincing instances of transfer, although near-random hardest-tier performance and missing controlled comparisons preclude standout status.
2. The cohort's strongest contribution delivers independently valuable heterogeneous physics infrastructure, an expressive benchmark and credible transfer results despite weak hardest-tier generalization and incomplete systems validation.
3. The strongest submission delivers independently valuable simulation infrastructure and credible transfer results, although near-random hardest-tier performance and missing controls prevent standout status.

---

## Reference Pool & Protocol Receipt

| # | Accepted Peer | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Prioritized Generative Replay | 14 | `0.120` | arXiv Preprint |
| 2 | Exploiting Structure in Offline Multi-Agent RL: The Benefits of Low Interaction Rank | 42 | `0.221` | arXiv Preprint |
| 3 | Scrutinize What We Ignore: Reining In Task Representation Shift Of Context-Based Offline Meta Reinforcement Learning | 15 | `0.095` | arXiv Preprint |
| 4 | Efficient Policy Evaluation with Safety Constraint for Reinforcement Learning | 22 | `0.134` | arXiv Preprint |
| 5 | GPUDrive: Data-driven, multi-agent driving simulation at 1 million FPS | 13 | `0.142` | arXiv Preprint |
| 6 | Online Reinforcement Learning in Non-Stationary Context-Driven Environments | 15 | `0.281` | arXiv Preprint |
| 7 | Inverse Attention Agents for Multi-Agent Systems | 16 | `0.151` | arXiv Preprint |
| 8 | ADAM: An Embodied Causal Agent in Open-World Environments | 24 | `0.261` | arXiv Preprint |
| 9 | Cross-Embodiment Dexterous Grasping with Reinforcement Learning | 18 | `0.185` | arXiv Preprint |
| 10 | Stem-OB: Generalizable Visual Imitation Learning with Stem-Like Convergent Observation through Diffusion Inversion | 22 | `0.141` | arXiv Preprint |

*The original merit score measures whether the paper clears the consensus bar. Adjusted P(accept) estimates the outcome of one submission. The original intervals apply only to the scores beside them.*
