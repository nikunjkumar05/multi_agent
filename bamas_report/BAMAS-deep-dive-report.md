# BAMAS: Structuring Budget-Aware Multi-Agent Systems â€” Deep-Dive Report

**Source PDF:** `bamas.pdf` (archived at `archive/v1-docs/bamas.pdf`)
**Venue:** The Fortieth AAAI Conference on Artificial Intelligence (AAAI-26), pp. 29802â€“29810
**Authors:** Liming YangÂ¹, Junyu LuoÂ¹, Xuanzhe LiuÂ¹, Yiling LouÂ², Zhenpeng ChenÂ³,â´ (*corresponding*)
Â¹ Peking University Â· Â² University of Illinois Urbana-Champaign Â· Â³ Nanyang Technological University Â· â´ Tsinghua University
**Contact/code:** yangliming2018@pku.edu.cn Â· https://github.com/chunfenri/BAMAS
**Keywords (metadata):** Multiagent Systems (MAS), Multiagent Planning, Coordination and Collaboration
**PDF metadata:** Title "BAMAS: Structuring Budget-Aware Multi-Agent Systems"; created 2026-03-14; copyright Â© 2026 AAAI.
**Figures:** extracted from the PDF and embedded below (`figures/fig1.png`, `figures/fig2.png`, `figures/fig3.png`). Tables are reproduced as Markdown.

> **Reading guide.** PDF page *N* = printed page 29801+*N*. "Deep-dive notes" sections are my analysis/critique, clearly separated from the paper's content. Everything else summarizes what the paper says.

---

## 1. Executive Summary

BAMAS answers a question the authors claim prior work ignores: **how do you design an LLM multi-agent system that hits a predefined cost budget while still performing well?**

The approach has three stages:

1. **Budget-constrained LLM provisioning** â€” an Integer Linear Programming (ILP) formulation that picks a subset of LLMs maximizing a recursively-defined "lexicographic" performance weight, subject to total estimated cost â‰¤ budget *B* and â‰¥ 2 LLMs selected.
2. **Topology selection** â€” an *offline* reinforcement-learning policy (one-shot REINFORCE with entropy regularization) that chooses among four collaboration topologies â€” Linear, Star, Feedback, Planner-Driven â€” conditioned on task description and budget.
3. **Instantiation & execution** â€” assigns the strongest selected LLMs to the most critical roles (critics/planner) and runs the chosen topology via a template scheduler or a generateâ€“critiqueâ€“revise loop.

Headline results (all vs. AutoGen / MetaGPT / ChatDev with the same two LLMs):

| Setting | Result |
|---|---|
| GSM8K, B = 1,625 | **95.3% acc**, avg cost 542.9 â€” ~AutoGen+DeepSeek's 95.4% at **62% lower cost** (vs 1,425.3) |
| MBPP, B = 1,250 | **82.6% acc**, avg cost 529.2 â€” vs SOTA-class 82.2â€“82.6% at **86% lower cost** (vs 3,735.1 for MetaGPT+DeepSeek) |
| MATH, B = 2,000 | **81.2% acc**, beating all listed baselines (77.6% best) at lower cost (646.0 vs 797.2) |
| Budget adherence | 0/1,319 OOB on GSM8K; 1â€“5/500 on MBPP; â‰¤30/1,000 (3%) on MATH |

**Bottom line:** BAMAS turns multi-agent design into a tunable, budget-parameterized optimization problem and, empirically, buys near-SOTA accuracy at a fraction of the cost â€” with an interpretable, budget-adaptive topology policy. Reported weaknesses (from a critical reading): small/homogeneous model pool, soft (not hard) budget enforcement, missing reward hyperparameters, and a couple of internal numeric inconsistencies. See Â§11.

---

## 2. Page Map

| PDF p. | Printed p. | Content |
|---|---|---|
| 1 | 29802 | Title block, abstract, introduction, contributions (start) |
| 2 | 29803 | Contributions (end), related work, methodology problem statement, LLM provisioning (ILP) |
| 3 | 29804* | **Figure 1** (overview), Eq. (2)â€“(4), topology library, offline-RL motivation |
| 4 | 29805 | Composite reward, REINFORCE loss + entropy reg, agent instantiation, evaluation setup (RQs, datasets) |
| 5 | 29806 | Available LLMs, metrics, baselines, BAMAS configuration, **Table 1** (GSM8K/MBPP), **Table 2** (MATH) |
| 6 | 29807 | **Figure 2** (costâ€“perf scatter), **Table 3** (OOB counts), RQ1 results, **Table 4** (Naive-CostAware), RQ2 (start) |
| 7 | 29808 | **Figure 3** (topology distributions), RQ2 (end), RQ3, conclusion |
| 8 | 29809 | Acknowledgements (NSFC 62325201), references (start) |
| 9 | 29810 | References (end) |

\* Printed page numbers in the PDF footer: p.1=29802, p.2=29803, p.3=29804 (Figure 1 page), p.4=29805, p.5=29806, p.6=29807, p.7=29808, p.8=29809, p.9=29810.

---

## 3. Page 1 (printed 29802) â€” Title, Abstract, Introduction

### 3.1 What the page contains
- **Title:** "BAMAS: Structuring Budget-Aware Multi-Agent Systems."
- **Abstract** â€” the whole pitch in one paragraph: LLM multi-agent systems are powerful but cost is ignored; BAMAS = (i) ILP-based LLM selection balancing performance vs cost, (ii) RL-based interaction-topology selection, (iii) instantiation/execution. Evaluated on three representative tasks vs state-of-the-art agent-construction methods; **comparable performance with up to 86% cost reduction**.
- **Introduction** â€” frames the cost problem:
  - Costs scale with token consumption across many LLM calls; depend on topology and reasoning depth; "difficult to scale reliably in production."
  - Existing frameworks (AutoGen, MetaGPT) use **reactive** strategies with limited costâ€“performance control; cost is treated as an afterthought.
  - Research question: *how can we design a multi-agent system that delivers strong task performance while adhering to a predefined cost budget?*
  - Key insight: since LLMs drive cost, budget management should start with **LLM allocation as constrained optimization**.
- **Contributions (begins):** introduces BAMAS as a framework for budget-constrained MAS construction, jointly optimizing LLM selection (ILP) and collaboration topology (RL). (Contribution 1 of 3; contributions 2 and 3 spill onto page 2.)
- Footnotes: corresponding author Zhenpeng Chen; AAAI-26 copyright notice; footer "The Fortieth AAAI Conference on Artificial Intelligence (AAAI-26) Â· 29802".

### 3.2 Deep-dive notes
- The framing is deliberately *deployment-facing*: "production", "unpredictability in cost", "scale reliably" â€” this is a systems paper wearing an AI-methods outfit.
- The 86% figure is accurate but cherry-picked from one cell (MBPP, MetaGPT-DeepSeek baseline); the paper's own tables show smaller but still large reductions elsewhere (62% GSM8K). Treat "up to" literally.
- No prior work is cited for *joint* budget+topology optimization â€” the claimed novelty is the combination, not either ingredient alone (both budget-aware cascades and MAS construction exist separately; see Related Work, p.2).

---

## 4. Page 2 (printed 29803) â€” Contributions, Related Work, Methodology (Problem Statement + Provisioning)

### 4.1 Contributions (complete)
1. **BAMAS framework** â€” joint ILP (LLM selection) + RL (topology selection) to maximize task performance within a fixed cost budget.
2. **Evaluation** â€” three datasets vs three SOTA agent-construction approaches; comparable performance, **up to 86% lower cost**.
3. **Open release** â€” code and data: https://github.com/chunfenri/BAMAS.

### 4.2 Related Work (two strands)
**Multi-agent systems.** MetaGPT (meta-programming, standardized SOPs, rigid pipelines), AutoGen (flexible dialogue loops, dynamic turn-taking), ChatDev (virtual software company, structured conversations). All demonstrate capability; **all pay limited attention to cost-efficiency**.

**Cost-efficiency AI.** Budget-aware computing and cascades: FrugalGPT (Chen, Zaharia, Zou 2024), Zhang et al. 2024 (budgeted cascades), Dekoninck et al. 2025 (unified routing/cascading), Li et al. 2025b (steering reasoning with budget), Zellinger et al. 2025 (early-abstention cascades), Arora & Zanette 2025 (reasoning efficiently). The paper positions itself as the first to do this *for multi-agent structuring* specifically.

### 4.3 Methodology â€” problem statement
Given a task *T*, available LLM pool *A*, and budget *B*: find (i) an optimal subset *P âŠ† A* and (ii) a collaboration topology *t*, such that the system achieves a favorable performanceâ€“cost trade-off under the budget. Each selected LLM is one agent. (Full name: "Budget-Aware Multi-Agent Structuring".)

### 4.4 Component 1 â€” Budget-Constrained LLM Provisioning
- **Selection philosophy:** *performance-first*. Motivated by Wang et al. 2024 (ACL): a single strong model often beats ensembles of weaker ones on complex reasoning. So BAMAS prioritizes the strongest LLMs it can afford.
- **Tiering:** All available LLMs (multiple instances of the same model allowed) are ranked into tiers **Aâ‚ (best) â€¦ A_L (worst)**, using the **LMSys Chatbot Arena Leaderboard** (Chiang et al. 2024) as the performance proxy â€” higher rank â‰ˆ better model.
- **Cost model (Eq. 1):** `cáµ¢ = T_in Â· P_in + T_out Â· P_out`
  - `T_in = 500` tokens, fixed: typical LLM input lengths are 128â€“256 (Li et al. 2025a); BAMAS doubles the upper bound (256â†’500) to account for context ingested from other agents in multi-agent settings.
  - `T_out` = **maximum observed output length over 50 sampled training instances** of the target dataset (an upper-bound estimate, since true usage is unknown pre-execution).
- **Decision weights (Eq. 2, bottom-up recursion):** `W_L = 1`; for higher tiers `Wáµ¢ = 1 + Î£_{j>i} W_j Â· âŒŠB / c_jâŒ‹`. The floor term is the max number of tier-*j* instances purchasable under *B*; the recursion guarantees **any single higher-tier LLM outweighs any budget-feasible bundle of lower-tier LLMs** â€” i.e., lexicographic optimality in (tier, tier, tier, â€¦).
- **ILP (Eq. 3):** binary variables `xáµ¢â±¼` (select j-th instance of i-th tier LLM). Maximize `Î£áµ¢ Î£â±¼ Wáµ¢Â·xáµ¢â±¼` subject to `Î£ cáµ¢Â·xáµ¢â±¼ â‰¤ B` and `Î£ xáµ¢â±¼ â‰¥ 2` (at least two LLMs â†’ a meaningful multi-agent setup).
- **Guarantee:** by the structure of `Wáµ¢`, the ILP optimum is lexicographically optimal â€” the best achievable "tier vector" within budget. This forms the foundation for downstream stages.

### 4.5 Deep-dive notes
- The ILP is **not** a cost minimizer under a performance constraint; it's a performance maximizer under a cost constraint â€” consistent with the "performance-first" stance, and with the empirical finding that strong single models dominate weak ensembles.
- `T_in = 500` is a deliberately conservative, hand-set constant; `T_out` is an *upper bound* from 50 samples. Both skew the cost model toward overestimation, which is the safe direction for budget adherence â€” but see Â§11 (limitations) on variance and tail behavior.
- Tiering by a **chatbot-arena proxy** is coarse: two models in adjacent tiers may differ less than the recursive weight gap implies. The `âŒŠB/câŒ‹` amplification can make the selection *very* greedy toward the top tier.
- Multiple instances of the *same* LLM are allowed (`xáµ¢â±¼` per instance) â€” the paper never explains how many duplicate slots exist per LLM in the pool, which matters for reproducibility (the candidate-set generation procedure is unspecified).

---

## 5. Page 3 (printed 29804) â€” Figure 1, Topology Selection Policy

### 5.1 Figure 1 â€” Overview of BAMAS
![Figure 1 â€” BAMAS overview](figures/fig1.png)

Three-stage pipeline, left â†’ right:

1. **â‘  Budget-Constrained LLM Provisioning** â€” LLM Set â†’ ranked (Rank, by LMSys) â†’ **Lexicographically Optimal ILP** (budget fed in as constraint) â†’ *Select* â†’ **Selected LLMs**.
2. **â‘¡ Agent Collaboration Topology Selection** â€” *Task Info* + *Budget* â†’ **Topo-Selection Policy Ï€_Î¸** (trained with Task Success Reward ðŸŽ¯ and Efficiency Reward ðŸ’°) â†’ picks from the **Topo Set**: Linear (chain), Star (hub-and-spoke), Feedback (cycle), Planner-Driven (tree).
3. **â‘¢ Agent Instantiation** â€” Selected LLMs + **Best Topo** â†’ **Topo-Based Execution** (agents in a loop around the task) â†’ **Best MAS**.

Layout note: the diagram orders stages â‘  â†’ â‘¡ â†’ â‘¢ left-to-right but numbers them â‘ , â‘¢, â‘¡ visually (â‘¢ sits between â‘  and â‘¡) â€” cosmetic quirk, not a logic change.

### 5.2 Component 2 â€” Agent Collaboration Topology Selection
- **Policy:** `Ï€_Î¸(t | T, B)` â€” selects topology `t âˆˆ ð’¯` conditioned on the task spec and budget.
- **Action space ð’¯** (curated, four topologies):
  | Topology | Cognitive strategy | Best suited for |
  |---|---|---|
  | **Linear** | Sequential reasoning; each agent builds on predecessor | Multi-step reasoning (Hong et al. 2024; Qian et al. 2024) |
  | **Star** | Parallel hypothesis generation/evaluation; divide-and-conquer | Decomposable / multi-perspective problems (Du et al. 2024; Zheng et al. 2023) |
  | **Feedback** | Generateâ€“andâ€“critique iterative refinement | Self-correction / quality enhancement (Madaan et al. 2023; Shinn et al. 2023) |
  | **Planner-Driven** | Central planner dynamically coordinates others; max flexibility | Open-ended / unstructured tasks, no predefined path (Yao et al. 2023b,a) |
- **Offline RL by design:** collecting online trajectories in LLM-MAS environments is "prohibitive" in cost and latency â†’ train on a **static dataset D** of pre-collected experiences.
- **Objective (Eq. 4):** `Î¸* = argmax_Î¸ J(Î¸) = argmax_Î¸ E_{tâˆ¼Ï€_Î¸, Ï„âˆ¼Exec(t,P)} [R_final(Ï„)]` where `Exec(t, P)` is the execution engine and `R_final` a composite reward (detailed page 4).

### 5.3 Deep-dive notes
- The topology library is intentionally small and *named* â€” good for interpretability (the authors sell this as a feature: "offering both adaptability and interpretability", p.1).
- Conditioning on **B** is what makes the policy budget-aware rather than just task-aware; the budget token enters the policy input, not just the reward.
- Offline one-shot choice = **no mid-trajectory switching**. The policy commits to a topology before execution; only Planner-Driven can adapt during execution (and it is never selected â€” see RQ3, p.7).

---

## 6. Page 4 (printed 29805) â€” Composite Reward, Learning Algorithm, Instantiation, Evaluation Setup

### 6.1 Composite Reward Function (Eq. 5)
`R_final(Ï„) = w_perf Â· R_perf + w_cost Â· R_cost` â€” weights are tunable hyperparameters governing the performance/cost trade-off.

- **Task Success Reward `R_perf`** â€” sparse, binary: `+C_succ` if task solved, `âˆ’C_fail` otherwise.
- **Cost Efficiency Reward `R_cost`** â€” promotes budget adherence:
  - `âˆ’C_overflow` (heavy penalty) if actual cost `C_actual(Ï„) > B`.
  - If successful: bonus `g Â· (1 âˆ’ C_actual(Ï„)/B)`, scaling with unspent budget.
  - **Efficiency bonus only for successful executions** â€” explicitly designed to block degenerate "spend nothing, output garbage" strategies.

### 6.2 Learning Algorithm & Loss (Eq. 6)
Offline REINFORCE tailored to a **one-shot decision** (choose *t*, receive `R_final` after the full trajectory). Loss on static dataset *D*:

`L(Î¸) = âˆ’ ÃŠ_(T,B,t,Ï„)âˆ¼D [ log Ï€_Î¸(t|T,B) Â· R_final(Ï„) ] âˆ’ Î² Â· H(Ï€_Î¸(Â·|T,B))`

1. **Policy-gradient term** â€” `âˆ’log Ï€_Î¸ Â· R_final`. The final trajectory reward acts as an advantage estimate for the single action; directly links decision to outcome; **avoids importance-sampling variance** typical of offline off-policy methods (Thomas & Brunskill 2016; Xie, Ma & Wang 2019).
2. **Entropy regularization** â€” `âˆ’Î² Â· H(Ï€_Î¸(Â·|T,B))`; entropy bonus keeps stochasticity, prevents premature collapse to one (suboptimal) topology, stabilizes training.

**Model selection:** parameters Î¸* achieving highest average composite reward across the entire offline dataset D are kept as the final policy.

### 6.3 Component 3 â€” Agent Instantiation
- **Role assignment:** Linear & Star â†’ all agents act as executors. Feedback â†’ **highest-weight LLMs are critics**, rest executors. Planner-Driven â†’ highest-weight = planner, second-highest = critic(s), remainder executors. Rationale: higher ILP weight â‡” stronger model â‡” sat in the most critical roles.
- **Execution engines:**
  - *Linear / Star:* template-based scheduler; sequential invocation; minimizes coordination overhead.
  - *Feedback:* executor(s) + dedicated critic run **generate â†’ critique â†’ revise**; critic **only audits, never computes**; if no issues â†’ executor's latest output is final; otherwise critique is routed back until acceptance **or a preset budget limit** (a second, execution-time budget guard â€” the only explicit runtime budget enforcement in the system).
  - *Planner-Driven:* planner orchestrates step-by-step per evolving requirements.

### 6.4 Evaluation Setup
**Research Questions**
- **RQ1 (Costâ€“performance trade-off):** vs existing MAS construction approaches?
- **RQ2 (Component analysis):** how essential are provisioning + topology selection vs a simplified greedy cost-aware strategy?
- **RQ3 (Topology selection):** does the policy adapt topology to task requirements and budget constraints?

**Datasets** (each dataset also generates the RL training data)
| Dataset | Domain | RL training corpus | Eval |
|---|---|---|---|
| **GSM8K** | Math word problems | First 1,000 of official train split | Full test set, 1,319 problems |
| **MBPP** | Python programming | All 374 train problems | Full 500-problem test set |
| **MATH** | Advanced math reasoning | Stratified sample (by difficulty & type), 1,000 | Stratified sample, 1,000 (preserves original distribution) |

### 6.5 Deep-dive notes
- Reward shaping is sensible but **none of the numeric constants are reported** (`w_perf, w_cost, C_succ, C_fail, C_overflow, g, Î²`, batch size, LR, network size, # epochs, seeds). Reimplementation requires guesswork â€” the open-source release presumably fills this gap but the paper itself does not.
- The efficiency bonus `gÂ·(1 âˆ’ C/B)` is **linear in savings**; no diminishing returns, no penalty asymmetry â€” combined with the hard `âˆ’C_overflow` cliff, the policy may learn overly conservative cut-offs near the boundary.
- Feedback's runtime budget cap is the *only* mechanism that actually enforces a budget during execution; ILP's constraint is on *estimated* per-call cost, not on realized spend. This mismatch is worth probing (see Â§11).
- MATH test is **stratified-sampled to 1,000** of the full set â€” not the full benchmark; comparability with published MATH numbers is approximate.

---

## 7. Page 5 (printed 29806) â€” LLMs, Metrics, Baselines, Configuration, Tables 1â€“2

### 7.1 Available LLMs (deliberately 2-model pool)
| Model | Role | Pricing (per 1M tokens) |
|---|---|---|
| **DeepSeek-V3** | High-performance | $0.27 input / $1.10 output |
| **GPT-4.1 nano** | Lower-perf, cost-efficient | $0.10 input / $0.40 output |

### 7.2 Metrics
- **Accuracy (Acc %)** â€” % of tasks with a correct solution (benchmark scoring).
- **Average Cost (Avg Cost)** â€” mean cost across all tasks; per call, Eq. (7): `Cost = (Î£_i P_in,iÂ·T_in,i + Î£_i P_out,iÂ·T_out,i) Ã— 10^6`. (The paper multiplies by 10â¶ for "clearer presentation"; units as printed â€” treat the numbers as scaled cost units, not dollars.)

### 7.3 Baselines
- **RQ1 baselines:** AutoGen, MetaGPT, ChatDev â€” each run in **two fixed-LLM versions** (DeepSeek-V3 and GPT-4.1 nano). **For MATH**, baselines use **GPT-4.1 nano only** (cost reasons).
- **RQ2 baseline (Naive-CostAware):** greedy config selection across **5 resource levels**; level *i* uses *i+1* identical agents with a **static linear topology**; **no ILP, no topology selection**. Variants: L1â€“L5 Ã— {DeepSeek-V3, GPT-4.1 nano}.
- Baselines get the **same two LLMs** as BAMAS â€” fair on model access, but it caps the absolute cost range of the comparison (no strong/expensive third model in the pool).

### 7.4 BAMAS configuration
- Minimum budget = estimated cost of a 2-LLM viable workflow: **500** (GSM8K/MBPP), **1,000** (MATH).
- Budget levels: GSM8K/MBPP = 500 / 875 / 1,250 / 1,625 / 2,000 â€” **note: the "Configuration" text prints "1,650" but every table and figure uses 1,625** (internal inconsistency; see Â§11).
- MATH = 1,000 / 2,000 / 3,000 (higher execution cost; fewer levels to control expense).

### 7.5 Table 1 â€” GSM8K & MBPP (verbatim)

**GSM8K**
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | DeepSeek-V3 | 1425.3 | 95.4 |
| AutoGen | GPT-4.1 nano | 475.3 | 89.7 |
| MetaGPT | DeepSeek-V3 | 3235.4 | 93.5 |
| MetaGPT | GPT-4.1 nano | 1012.3 | 86.8 |
| ChatDev | DeepSeek-V3 | 2733.1 | 95.0 |
| ChatDev | GPT-4.1 nano | 800.5 | 90.1 |
| **BAMAS** | **B = 500** | **222.4** | **87.9** |
| **BAMAS** | **B = 875** | **421.6** | **92.4** |
| **BAMAS** | **B = 1,250** | **447.0** | **94.9** |
| **BAMAS** | **B = 1,625** | **542.9** | **95.3** |
| **BAMAS** | **B = 2,000** | **542.6** | **95.1** |

**MBPP**
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | DeepSeek-V3 | 2661.3 | 80.8 |
| AutoGen | GPT-4.1 nano | 666.1 | 71.4 |
| MetaGPT | DeepSeek-V3 | 3735.1 | 82.2 |
| MetaGPT | GPT-4.1 nano | 1115.4 | 71.8 |
| ChatDev | DeepSeek-V3 | 3635.1 | 81.2 |
| ChatDev | GPT-4.1 nano | 1020.1 | 70.0 |
| **BAMAS** | **B = 500** | **153.7** | **73.8** |
| **BAMAS** | **B = 875** | **316.0** | **80.4** |
| **BAMAS** | **B = 1,250** | **529.2** | **82.6** |
| **BAMAS** | **B = 1,625** | **630.5** | **82.2** |
| **BAMAS** | **B = 2,000** | **811.0** | **82.2** |

### 7.6 Table 2 â€” MATH (verbatim)
| Approach | Setting | Avg Cost | Acc % |
|---|---|---|---|
| AutoGen | GPT-4.1 nano | 797.2 | 77.6 |
| MetaGPT | GPT-4.1 nano | 1380.0 | 67.1 |
| ChatDev | GPT-4.1 nano | 1338.7 | 75.5 |
| **BAMAS** | **B = 1,000** | **339.4** | **72.1** |
| **BAMAS** | **B = 2,000** | **646.0** | **81.2** |
| **BAMAS** | **B = 3,000** | **870.7** | **82.7** |

### 7.7 Deep-dive notes
- BAMAS's GSM8K curve is **nearly flat in cost above B=1,250** (447.0 â†’ 542.9 â†’ 542.6) while accuracy saturates (94.9 â†’ 95.3 â†’ 95.1) â€” evidence the ILP stops adding expensive tiers once saturated, i.e., diminishing returns are being exploited, not just requested.
- On MBPP, cost **rises steadily with B** (153.7 â†’ 811.0) and accuracy plateaus at ~82% from B=1,250 â€” the extra budget buys little; a rational operator should stop at Bâ‰ˆ1,250.
- MATH is the only benchmark where BAMAS shows monotonic acc gains across the full range (72.1 â†’ 81.2 â†’ 82.7) â€” the hardest tasks keep profiting from budget.
- **Caveat:** MATH baselines are nano-only, so "BAMAS surpasses existing approaches" on MATH is vs nano-tier baselines only; no DeepSeek-V3 baseline number for MATH is reported (cost excuse), which weakens the "comparable-or-superior" claim there.

---

## 8. Page 6 (printed 29807) â€” Figure 2, Budget Adherence, RQ1, Table 3, RQ2/Table 4

### 8.1 Figure 2 â€” Cost vs Accuracy (log-cost x-axis)
![Figure 2 â€” Average cost and accuracy](figures/fig2.png)

Three panels (GSM8K, MBPP, MATH). Encodings: circles = DeepSeek-V3 baselines, squares = GPT-4.1 nano baselines (color = framework: blue AutoGen, orange MetaGPT, green ChatDev); red/blue diamond-ish points = Naive-CostAware; **purple line with markers = BAMAS budget sweep**; red squares far right = Naive-CostAware (GPT). The purple BAMAS curve sits **upper-left** of the baselines in all three panels â€” strictly better cost at equal accuracy â€” and is the only *parameterized* curve (tunable by B).

### 8.2 RQ1 â€” Costâ€“Performance Trade-off (claims)
- BAMAS is **tunable**: raising budget consistently raises accuracy (all three datasets) â€” unlike fixed baselines.
- **GSM8K @ B=1,625:** 95.3% @ cost 542.9 â€” matches AutoGen+DS (95.4%) at **62% lower cost** (vs 1,425.3).
- **MBPP @ B=1,250:** 82.6% @ 529.2 â€” vs SOTA 82.2% (MetaGPT+DS) @ 3,735.1 â€” **86% cost reduction** ("an 86% reduction" per paper).
- **MATH @ B=2,000:** 81.2% @ 646.0 â€” beats all baselines (best 77.6% AutoGen+nano) at **lower cost** (vs 797.2).

### 8.3 Budget adherence â€” Table 3 (out-of-budget, OOB, counts; verbatim)
| Budget | GSM8K | MBPP | MATH |
|---|---|---|---|
| 500 | 0 / 1,319 | 1 / 500 | â€“ |
| 875 | 0 / 1,319 | 3 / 500 | â€“ |
| 1,000 | â€“ | â€“ | 11 / 1,000 |
| 1,250 | 0 / 1,319 | 5 / 500 | â€“ |
| 1,625 | 0 / 1,319 | 3 / 500 | â€“ |
| 2,000 | 0 / 1,319 | 3 / 500 | 30 / 1,000 |
| 3,000 | â€“ | â€“ | 0 / 1,000 |

- GSM8K: **zero OOB** at every budget. MBPP: 1â€“5 OOB (worst 1% at B=1,250). MATH: 11 OOB @1,000, **30 OOB @2,000 (3%)**, 0 @3,000. Paper: "OOB occurrences are rare."
- Note the MATH U-shape is non-monotonic (30 at B=2,000, 0 at B=3,000) â€” plausibly because higher budget â†’ fewer hard truncations; not explained by the authors.

### 8.4 RQ2 â€” Component Analysis vs Naive-CostAware (Table 4; verbatim)
**GSM8K / MBPP** (DS = DeepSeek-V3; GPT = GPT-4.1 nano)
| Approach | Setting | GSM8K cost | GSM8K acc | MBPP cost | MBPP acc |
|---|---|---|---|---|---|
| Naive-CostAware | L1 & DS | 615.8 | 95.1 | 1037.1 | 80.8 |
| Naive-CostAware | L2 & DS | 1063.5 | 91.7 | 1379.1 | 81.6 |
| Naive-CostAware | L3 & DS | 1389.9 | 95.1 | 1770.1 | 79.8 |
| Naive-CostAware | L4 & DS | 1574.8 | 94.6 | 1919.3 | 79.2 |
| Naive-CostAware | L5 & DS | 1650.8 | 95.3 | 2106.7 | 78.6 |
| Naive-CostAware | L1 & GPT | 216.7 | 89.7 | 352.1 | 73.0 |
| Naive-CostAware | L2 & GPT | 557.0 | 89.4 | 662.4 | 72.2 |
| Naive-CostAware | L3 & GPT | 562.4 | 88.6 | 673.4 | 72.6 |
| Naive-CostAware | L4 & GPT | 564.7 | 89.4 | 677.9 | 73.6 |
| Naive-CostAware | L5 & GPT | 565.2 | 89.8 | 671.8 | 73.6 |
| **BAMAS** | **B = 500** | **222.4** | **87.9** | **153.7** | **73.8** |
| **BAMAS** | **B = 875** | **421.6** | **92.4** | **316.0** | **80.4** |
| **BAMAS** | **B = 1,250** | **447.0** | **94.9** | **529.2** | **82.6** |
| **BAMAS** | **B = 1,625** | **542.9** | **95.3** | **630.5** | **82.2** |
| **BAMAS** | **B = 2,000** | **542.6** | **95.1** | **811.0** | **82.2** |

Key comparisons:
- **GSM8K:** BAMAS ties Naive-CostAware's peak accuracy (95.3%) at **542.9 vs 1,650.8** â€” ~3Ã— cheaper.
- **MBPP:** BAMAS achieves **higher** peak accuracy (82.6% vs 81.6%) at **529.2 vs 1,379.1**.
- Naive-CostAware's GPT variants plateau ~89% (GSM8K) / ~73â€“74% (MBPP) regardless of level â€” adding identical weak agents doesn't help; BAMAS's tiered ILP + topology choice does.
- Authors conclude: both **LLM provisioning and topology selection are necessary**; joint optimization > greedy. Similar (unshown, "similar trends", MATH noted only via Figure 2).

### 8.5 Deep-dive notes
- Naive-CostAware L_i uses *i+1 identical* agents + linear topology â€” a straw-man-ish but honest greedy baseline; it does not isolate *provisioning* vs *topology* contributions (no ablation like "ILP-only, fixed-topology" or "topology-RL-only, random-tier"). The RQ2 design supports "vs simple greedy", not "each component's marginal value". Strictly, the paper claims "necessity of both" â€” supported directionally, not decomposed.
- BAMAS B=500 (87.9%) is actually **worse** than Naive L1&DS (95.1% @ 615.8) â€” i.e., at very tight budgets BAMAS trades accuracy down sharply. The ILP at B=500 presumably picks 2 cheap (nano) agents, sacrificing DeepSeek-V3 entirely; greedy with identical DS agents can afford 2 DS copies? No â€” 615.8 > 500, so L1&DS isn't budget-feasible under 500; the comparison is cross-budget, not budget-matched. Fair, but worth stating: at equal *feasibility*, BAMAS dominates.
- The 10-point GSM8K drop from B=875â†’500 (92.4â†’87.9) shows the budget cliff is real; practitioners choosing B=500 get a materially weaker system.

---

## 9. Page 7 (printed 29808) â€” Figure 3 (Topology Selection), RQ3, Conclusion

### 9.1 Figure 3 â€” Topology distributions
![Figure 3 â€” Topology distributions](figures/fig3.png)

**Overall (pies):**
- **GSM8K:** Linear 40.1% Â· **Feedback 40.1%** Â· Star 19.8%
- **MBPP:** **Linear 67.8%** Â· Star 32.2% (Feedback never chosen)
- **MATH:** **Feedback 69.8%** Â· Star 30.2% (Linear never chosen)

**By budget (stacked bars, read from chart):**
- GSM8K â€” 500: all Linear Â· 875: Linear (â‰ˆall, sliver of Feedback) Â· 1250: Star (â‰ˆall, sliver Feedback) Â· 1625: Feedback (â‰ˆall, sliver Star) Â· 2000: Feedback (â‰ˆall)
- MBPP â€” 500: all Star Â· 875: â‰ˆ60% Star + â‰ˆ40% Linear Â· 1250/1625/2000: all Linear
- MATH â€” 1000: â‰ˆ66% Star + â‰ˆ34% Feedback Â· 2000: â‰ˆ23% Star + â‰ˆ77% Feedback Â· 3000: â‰ˆFeedback only
- **Planner-Driven: never selected anywhere** (red absent from every bar/pie).

### 9.2 RQ3 â€” Findings
- **Task-specific topology selection:** math reasoning (GSM8K/MATH) â†’ **Feedback** (40.1% / 69.8%) â€” iterative refinement helps; higher share on MATH (harder problems). Code generation (MBPP) â†’ **Linear** (67.8%) â€” progressive refinement / multi-step generation.
- **Risk-averse & budget-dependent:** under tight budgets the policy favors **Linear & Star** (no critic â†’ lower complexity, lower overrun risk). As budget grows, the policy shifts toward **Feedback** (higher ceiling, higher baseline cost & overrun risk). "Effectively adaptsâ€¦ balancing potential gains against financial risk."
- **Diversity correlates with dataset diversity:** GSM8K picks are highly uniform per budget; MATH & MBPP (more heterogeneous problem types) show mixed distributions at some budget levels.
- **Planner-Driven never selected:** the RL agent learns its high cost and instability (a bad plan derails everything) make it suboptimal; structured patterns yield higher, more reliable rewards.

### 9.3 Conclusion
BAMAS = (1) ILP LLM allocation within budget, (2) offline RL topology selection, (3) instantiation with selected LLMs + topology. Results: state-of-the-art costâ€“performance trade-off; comparable or superior accuracy at substantially lower cost.

### 9.4 Deep-dive notes
- The per-budget bars reveal something the prose understates: **topology choice flips discontinuously with B** (GSM8K: Linear â†’ Star â†’ Feedback). This looks like the policy reacting to feasibility cliffs (what the budget buys at each level) rather than smooth interpolation â€” sensible, but it means small budget changes can swap the *entire* execution strategy.
- GSM8K's uniform-per-budget behavior + MBPP's hard switch to all-Linear at â‰¥1250 suggests the policy may be exploiting dataset-level statistics (i.e., memorizing "for this benchmark, topology X at budget Y") rather than per-instance reasoning â€” a generalization caveat worth flagging for deployment on unseen distributions.
- Planner-Driven's zero usage may indicate a **reward-design artifact** (extreme variance of planner trajectories under sparse binary reward), not necessarily planner uselessness; the paper does not ablate reward shaping to disentangle this.

---

## 10. Pages 8â€“9 (printed 29809â€“29810) â€” Acknowledgements & References

- **Acknowledgements:** NSFC grant **62325201** (National Natural Science Foundation of China).
- **References (38 entries, selection):** ACL 2025/2024 LLM-efficiency works (Arora & Zanette 2025; Zellinger et al. 2025; Li et al. 2025b), frugal cascades (FrugalGPT 2024; Zhang et al. 2024), MAS frameworks (MetaGPT, AutoGen, ChatDev, CAMEL-likes), RL/offline RL (Williams 1992 REINFORCE; Thomas & Brunskill 2016; Xie et al. 2019), benchmarks (GSM8K, MBPP, MATH, Chatbot Arena), test-time methods (Self-Refine, Reflexion, ReAct, Tree of Thoughts), judges (Zheng MT-Bench).
- No appendices, no ethics/limitations section, no broader-impact statement, no dataset/license details beyond GitHub link.

---

## 11. Cross-Cutting Critical Analysis

### 11.1 Strengths
1. **Genuinely budget-first design** â€” constraint enters ILP, policy input, reward, *and* execution-time Feedback cap; not bolted on post-hoc.
2. **Interpretable** â€” named topologies, visible per-budget choices (Figure 3); practitioners can audit *why* the system spends.
3. **Tunable at inference time** â€” one dial (B) traces a costâ€“accuracy frontier; no retraining needed per operating point.
4. **Rare honesty:** OOB counts are reported per budget (Table 3), including failures (30/1000 @ MATH B=2,000).
5. **Open artifacts** â€” code + data promised at github.com/chunfenri/BAMAS.

### 11.2 Limitations & weaknesses (analyst critique â€” not the paper's own list)
1. **Tiny, homogeneous pool.** Two models, both cheap-ish, pricing ratio ~2.7Ã—; no Llama/Qwen/open-weight, no frontier model (e.g., GPT-5-class). Whether the method scales to *heterogeneous, wide-spread* pools (where tiering is genuinely hard) is untested.
2. **Cost model is estimate-based, not enforced.** `T_in=500` fixed; `T_out` = max of 50 samples (an upper bound). Realized costs can exceed estimates (hence Table 3's non-zero OOB). ILP feasibility â‰  runtime guarantee; only Feedback's budget cap is a true runtime guard (and only for that topology).
3. **Missing hyperparameters.** Reward weights, thresholds, Î², architecture, seeds, training-set construction details â†’ **not reproducible from the paper alone**; relies on the repo.
4. **No component-wise ablation.** RQ2 compares against greedy; no "ILP-only / fixed-topology" vs "fixed-subset / RL-topology" decomposition â€” the claimed necessity of *both* components is directional, not isolated.
5. **No statistical significance.** Single-run(?) accuracies with no CIs/error bars; differences of ~1â€“2 pts (e.g., 82.6 vs 82.2) are within plausible noise.
6. **Unfair MATH baseline coverage.** Baselines nano-only on MATH; BAMAS wins by default on cost-adjusted comparisons there.
7. **Internal inconsistency:** budget level printed as "1,650" in Configuration vs **1,625** everywhere else (Tables 1/3/4, Figure 2). Cosmetic but sloppy for a camera-ready.
8. **Units ambiguity:** Eq. (7)'s Ã—10â¶ rescaling is never defined in real currency terms; "Avg Cost" is effectively a scaled score, hindering direct dollar interpretation.
9. **Stratified MATH subset** (1,000/12,500) rather than full benchmark â€” results not directly comparable to full-MATH leaderboard numbers.
10. **Policy possibly overfit to benchmark statistics** (per-budget uniformity on GSM8K); robustness to unseen domains unproven.
11. **Lexicographic ILP can starve diversity:** weight recursion guarantees top-tier dominance, so under loose budgets the system likely picks top-tier duplicates â€” diversity of reasoning (often the point of MAS) is not rewarded.

### 11.3 Claims vs Evidence
| Claim (paper) | Evidence | Verdict |
|---|---|---|
| "Comparable performance, up to 86% cost reduction" | Tables 1â€“2, Fig. 2 | Supported (86% = MBPP vs MetaGPT-DS; other cells lower) |
| "Adheres to predefined budgets" | Table 3 (0 OOB GSM8K; â‰¤3% MATH) | Mostly supported; soft guarantee, occasional breach |
| "Joint optimization â‰« greedy baseline" | Table 4 | Supported directionally; not decomposed per component |
| "Policy adapts topology to task & budget" | Fig. 3, RQ3 | Supported descriptively; risk of benchmark overfitting unaddressed |
| "Lexicographic optimality of ILP" | Eq. 2â€“3 (proof by construction) | Mathematically coherent given estimated costs |
| "SOTA costâ€“performance trade-off" | Tables 1â€“2, Fig. 2 | Supported within 2-model pool & nano/DS family only |

### 11.4 Questions to the authors / future work
- Exact reward constants and training pipeline? (reproducibility)
- Does BAMAS hold with a 10â€“20 model heterogeneous pool? (scalability of tiering)
- Runtime hard-budget enforcement (token counter + early stop) for all topologies?
- Per-instance (not per-benchmark) topology conditioning â€” does the policy generalize OOD?
- Ablation: provisioning-only vs topology-only vs joint.
- Variance across seeds; significance testing.

---

## 12. Consolidated Takeaways

1. **BAMAS = LLM selection (ILP, lexicographic performance weights) + topology selection (offline REINFORCE, entropy-regularized, composite success/cost reward) + role-weighted instantiation.**
2. **Tunable frontier, not a fixed system** â€” B is the single inference-time dial; gains saturate (GSM8K flat above ~1,250; MBPP plateau ~82%).
3. **Best value points:** GSM8K Bâ‰ˆ1,250â€“1,625 (â‰ˆ95% @ ~450â€“543), MBPP B=1,250 (82.6% @ 529), MATH B=2,000 (81.2% @ 646).
4. **Topology policy is legible and budget-aware:** Linear/Star under tight budgets; Feedback as budget grows; **Planner-Driven is never chosen**; math â†’ Feedback, code â†’ Linear.
5. **Budget adherence is good but soft** â€” occasional OOB (MBPP â‰¤5/500; MATH â‰¤30/1000); hard enforcement exists only inside Feedback's critique loop.
6. **For practitioners:** treat BAMAS as a costâ€“accuracy *compiler* for MAS design â€” and verify on *your* model pool before trusting the absolute numbers.

---

## Appendix A. Formula Sheet
| # | Equation | Meaning |
|---|---|---|
| (1) | `cáµ¢ = T_inÂ·P_in + T_outÂ·P_out` | Per-call cost estimate (T_in=500 fixed; T_out=max over 50 training samples) |
| (2) | `Wáµ¢ = 1 + Î£_{j>i} W_j Â· âŒŠB/c_jâŒ‹` | Recursive tier weight â‡’ lexicographic optimality |
| (3) | `max Î£ Wáµ¢xáµ¢â±¼` s.t. `Î£ cáµ¢xáµ¢â±¼ â‰¤ B`, `Î£ xáµ¢â±¼ â‰¥ 2` | The ILP |
| (4) | `Î¸* = argmax E[R_final(Ï„)]` | Topology policy objective |
| (5) | `R_final = w_perfÂ·R_perf + w_costÂ·R_cost` | Composite reward |
| (6) | `L(Î¸) = âˆ’ÃŠ[log Ï€Â·R_final] âˆ’ Î²Â·H(Ï€)` | REINFORCE + entropy regularization |
| (7) | `Cost = (Î£ P_inÂ·T_in + Î£ P_outÂ·T_out) Ã— 10^6` | Reported cost metric (scaled units) |

**Reward details:** `R_perf = Â±C_succ/C_fail` (binary); `R_cost = âˆ’C_overflow` if `C_actual > B`, else bonus `gÂ·(1 âˆ’ C_actual/B)` **only if successful**.

## Appendix B. Reproducibility Checklist
- [x] Datasets identified (GSM8K/MBPP/MATH, splits & sampling described)
- [x] Models & prices listed (2 models)
- [ ] Hyperparameters (Î², w's, C's, network, LR, epochs, seeds) â€” **missing**
- [x] Training data construction (splits above; 50-sample T_out estimate)
- [x] Code/data release announced (GitHub)
- [ ] Significance testing / CIs â€” **missing**
- [ ] Full benchmark (MATH fully sampled) â€” **no (1,000-stratified)**

## Appendix C. Extracted Assets
- `bamas_report/figures/page-1..9.png` â€” full-page renders (2Ã— scale) for reference
- `figures/fig1.png` (overview), `fig2.png` (costâ€“perf scatter), `fig3.png` (topology distributions)
- Raw text extraction: `%TEMP%\opencode\bamas_text.txt`

*Report generated from `archive/v1-docs/bamas.pdf` (9 pages, AAAI-26, pp. 29802–29810). Figures cited from the PDF; all quantitative claims traced to specific pages/tables above. "Deep-dive notes" and §11 are analytical critique, not the authors' statements.*

