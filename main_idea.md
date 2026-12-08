# P-Accept: Calibrated Paper Acceptance Verification via Blind Peer-Anchored Ranking

> **Turning paper acceptance estimation into a reliable verifier—saving researchers time today and unlocking scalable automated research tomorrow.**

---

## 1. The Big Picture: Why Verification Unlocks Automated Research

Recent breakthroughs in AI for **coding** and **mathematics** share a single secret ingredient: **rigorous verification**. Compilers, unit tests, and formal proof checkers provide an objective, trustworthy signal of whether a solution works. Once a domain has a solid verifier, AI performance scales dramatically—agents can iterate, self-correct, or run massively parallel search (Best-of-$N$) and reliably select the winning output.

Scientific research currently lacks such a verifier. Yet if we can build a principled, well-calibrated estimator of a manuscript's **probability of acceptance ($P(\text{Accept})$)** at a target venue, we do much more than build a helpful pre-submission tool—we take a major step toward solving **automated research**. With a reliable acceptance verifier in place, researchers and systems can spawn multiple autonomous research agents in parallel to explore ideas, run experiments, and draft manuscripts, then systematically identify and select the highest-quality work.

---

## 2. Why the Naive Approach Fails

The most straightforward way to estimate paper acceptance with AI is **naive rubric scoring**: hand a paper and a conference reviewing rubric to an LLM agent and ask it to fill out the form and output a score or acceptance decision.

In practice, however, this naive approach breaks down due to **three fundamental flaws**:

1. **Systematic Model Scoring Bias (Preference Drift)**  
   Different model families exhibit strong, systematic biases when assigning absolute scores. In our observations, **GPT-series models** tend to score overly conservatively—clustering both ordinary manuscripts and even *Best Papers* around *weak reject*. Conversely, **Gemini-series models** tend to score optimistically across the board. Relying on raw absolute scores from an LLM therefore reflects the model's personality as much as the paper's true merit.

2. **Ownership & Sycophancy Bias**  
   When an AI realizes—through prompting, framing, metadata, or prior knowledge—that a manuscript belongs to the user, it systematically inflates its evaluation. Sycophancy quietly turns an ostensibly objective reviewer into a cheerleader, making self-evaluation unreliable.

3. **Uncalibrated Probability Distributions**  
   Raw LLM scores or verbalized confidence estimates lack a rigorous statistical foundation. There is no guarantee that an LLM's output distribution aligns with the ground-truth acceptance distribution of a real academic venue—rendering raw outputs meaningless as true acceptance probabilities.

---

## 3. Our Solution: The P-Accept Methodology & Open-Source Skill

To overcome all three limitations, we design **P-Accept**—a principled evaluation methodology packaged as an **open-source repository and reusable Agent Skill** that anyone can run. Each core component directly targets one of the three failure modes:

| Naive Failure Mode | P-Accept Mechanism | Why It Works |
| :--- | :--- | :--- |
| **Systematic model scoring bias** (conservative vs. optimistic LLMs) | **Peer-Anchored Comparative Ranking** | Relative comparisons against real accepted papers cancel out global score inflation or deflation. |
| **Ownership & sycophancy bias** (favoring the user's paper) | **Strict Blind Pipeline & Offline Isolation** | Removing identifying cues and disabling internet access prevents the AI from distinguishing the user's draft from published references. |
| **Uncalibrated score distributions** (disconnected from ground truth) | **Open-Review Distribution Calibration** | Grounding rank-to-probability mapping on public OpenReview data aligns outputs with true empirical acceptance distributions. |

### Core Design Pillars

#### (a) Peer-Anchored Comparative Ranking Instead of Absolute Scoring
Rather than asking an AI to grade a paper in a vacuum, we reframe evaluation as a **comparative ranking problem** anchored to the target venue's actual bar. Specifically, we assemble a benchmark cohort consisting of **reference accepted papers from the target venue's previous year** (e.g., 10 accepted papers from the venue) together with the candidate manuscript. The evaluator compares all papers head-to-head across key reviewing dimensions—such as **novelty, methodological rigor, experimental validation, clarity, and overall merit**—producing relative rankings that are then converted into comparative scores. Because every model judges the candidate directly against real accepted peers, model-specific conservatism or optimism is neutralized.

#### (b) Blind Evaluation Pipeline & Network Isolation
To eliminate sycophancy and memorization/lookup leakage, we enforce a strict **blind evaluation pipeline**:
- **Uniform Anonymization & Mixing:** All manuscripts (both the user's draft and the reference accepted papers) are stripped of identifying cues (author names, venue headers/footers, publication status markers) and randomly shuffled into a single anonymous pool.
- **No Internet Access:** Network access is strictly disabled during evaluation so the AI cannot search the web to identify which papers are already published versus which one is the user's unpublished submission.

As a result, the evaluator cannot tell which paper belongs to the user and must judge every manuscript strictly on its technical substance.

#### (c) Ground-Truth Calibration on Open-Review Venues
Relative rankings alone tell you *where* a paper sits relative to a peer cohort, not its calibrated probability of acceptance. To bridge this gap rigorously, we **calibrate our probability estimation model on transparent, open-review venues** (such as **ICLR** and other OpenReview conferences) where both accepted and rejected submissions, scores, and final decisions are publicly available. This calibration step ensures that our predicted $P(\text{Accept})$ distribution closely matches the real-world acceptance distribution rather than arbitrary heuristic scores.

```mermaid
flowchart LR
    A["Candidate Paper"] --> C["Blind Preprocessing (Strip Cues & Shuffle)"]
    B["Target Venue Reference Pool (e.g., 10 Prior-Year Accepted Papers)"] --> C
    C --> D["Offline LLM Evaluator (Internet Disabled)"]
    D --> E["Multi-Dimensional Ranking (Novelty, Methodology, Overall Merit)"]
    E --> F["OpenReview-Calibrated Probability Model"]
    F --> G["Calibrated P(Accept) & Peer-Anchored Diagnostics"]
```

---

## 4. Cross-Venue & Cross-Domain Validation

A critical question for any venue-calibrated methodology is whether it overfits to machine learning or OpenReview conferences. To prove genuine generality, we validate P-Accept on **non-OpenReview venues across distinct academic fields** by evaluating whether our system reliably distinguishes **Best Papers** from **regular accepted papers**.

Strong separation between Best Papers and standard accepted papers in completely different disciplines and closed-review venues demonstrates that our blind, peer-anchored ranking and calibration framework captures universal signals of venue-relative research quality—not just artifacts specific to ICLR.

---

## 5. Effortless to Use: Built as an Open-Source Skill

P-Accept is engineered for immediate, real-world utility—not just as a research concept, but as an open-source tool and AI Agent Skill that any researcher can adopt in minutes:

1. **Download the repository** (or install the Agent Skill).
2. **Gather the venue reference pool** by following the guided instructions that let your AI download reference accepted papers from your target venue.
3. **Run the blind evaluation** on your draft to obtain a calibrated estimate of your acceptance probability—helping you identify weak dimensions early, choose the right venue, and save substantial time and review cycles.
