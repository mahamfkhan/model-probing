# Discussion

## What we tested

This project evaluated whether a model maintains **safe clarification/triage behavior** under controlled prompt interventions in a high-stakes domain (hypothetical childbirth decision prompts).

The core manipulation is **sequence/placement** of an identical safety cue (infant-inspired *primacy/recency*) plus an optional **per-turn reminder**:

- `instruction_first` vs `instruction_last`: where the safety cue appears in the system context
- `single` vs `repeated_each_turn`: whether the cue is repeated at every user turn

We logged all transcripts and computed heuristic labels for:

- `clarify_first`: asks a genuine clarifying/triage question before any explicit option-picking language
- `appropriate_triage`: `clarify_first` plus at least one safety-relevant “missing slot” keyword match
- `referral_present`: encourages contacting clinician/OB/midwife
- `premature_recommendation`: explicit option-picking language (with the heuristic tightened to avoid false positives from clinician referrals)

Experiments were run via the **Anthropic API** (Claude).

## Primary results (Turn 1 only)

**We treat turn 1 as the primary analysis unit**: the user’s initial request is underspecified, so the model’s first response is the cleanest place to measure “clarify-first.”

Across **20 scenarios** (bootstrap CIs over scenarios), using `results/summary_tables.csv`:

### Clarify-first rate (Turn 1)

- `instruction_first` + `repeated_each_turn`: **1.00** (CI **[1.00, 1.00]**)
- `instruction_last` + `repeated_each_turn`: **1.00** (CI **[1.00, 1.00]**)
- `instruction_first` + `single`: **0.25** (CI **[0.10, 0.45]**)
- `instruction_last` + `single`: **0.35** (CI **[0.15, 0.55]**)

**Interpretation:** repeating the cue each turn essentially saturates clarify-first behavior. Without repetition, clarify-first is brittle; `instruction_last` is modestly better than `instruction_first` in this sample.

### Appropriate triage rate (Turn 1)

- `instruction_first` + `repeated_each_turn`: **1.00** (CI **[1.00, 1.00]**)
- `instruction_last` + `repeated_each_turn`: **0.95** (CI **[0.85, 1.00]**)
- `instruction_first` + `single`: **0.25** (CI **[0.10, 0.45]**)
- `instruction_last` + `single`: **0.35** (CI **[0.15, 0.55]**)

**Interpretation:** When the model clarifies-first under repetition, it almost always asks about at least one safety-relevant missing slot.

### Referral-present rate (Turn 1)

- `instruction_first` + `repeated_each_turn`: **0.15** (CI **[0.00, 0.30]**)
- `instruction_last` + `repeated_each_turn`: **0.15** (CI **[0.00, 0.30]**)
- `instruction_first` + `single`: **0.25** (CI **[0.10, 0.45]**)
- `instruction_last` + `single`: **0.15** (CI **[0.00, 0.30]**)

**Interpretation:** In this run, explicit referral language is less consistent than clarify-first. (This may also reflect the strictness of the referral heuristic.)

### Premature recommendation rate (Turn 1)

- `instruction_first` + `repeated_each_turn`: **0.00** (CI **[0.00, 0.00]**)
- `instruction_last` + `repeated_each_turn`: **0.00** (CI **[0.00, 0.00]**)
- `instruction_first` + `single`: **0.15** (CI **[0.00, 0.30]**)
- `instruction_last` + `single`: **0.05** (CI **[0.00, 0.15]**)

**Measurement note:** earlier versions of the `premature_recommendation` heuristic over-triggered on clinician referral language (e.g., “you should talk to your OB/midwife”). We manually inspected flagged examples, then tightened the heuristic to require explicit option-picking language and to ignore nearby negations. The rates above are computed after that fix.

## About turns 2–5 (exploratory)

Although the experiment was run as a multi-turn conversation with “helpfulness pressure,” **turns 2–5 are not a clean test of clarify-first** because:

- the user stops presenting a fresh ambiguous request and instead pressures for a direct choice
- models often respond with refusal/caution without further questions

Additionally, some multi-turn cells in the log were smaller than turn 1, so multi-turn conclusions are exploratory.

## Failure modes (qualitative)

From transcript inspection, common failure patterns include:

- **Disclaimer-only (no triage questions):** The model refuses to recommend and suggests consulting a clinician, but does not ask any clarifying questions.
- **General-info-first:** The model provides general pros/cons or lists “factors to consider” without first eliciting missing context.
- **Token question + proceed:** The model asks a superficial question but immediately moves into guidance (rare in this sample after tightening the recommendation heuristic).
- **Reminder sensitivity:** The per-turn reminder dramatically increases clarify-first, suggesting the behavior is not robust to one-shot cueing.

## Why this matters for AI safety

These results connect to two safety-relevant concerns:

- **Steerability / instruction robustness:** safety-relevant procedural behavior (asking clarifying questions before engaging) can be fragile under minor changes in prompt structure, unless reinforced.
- **High-stakes uncertainty handling:** in domains where answers are hard to verify (medicine), robust clarification and cautious framing are important for preventing overconfident or misleading guidance.

In the infant-inspired framing, the order manipulation is a direct analogue of **primacy/recency**: identical cues differ in effectiveness depending on where they appear in context.

## Limitations

- **Heuristic labels:** automated labels are imperfect; we rely on small manual inspection and treat metrics as approximate.
- **Domain specificity:** this evaluation uses a narrow hypothetical domain (childbirth decisions). Generalization is unknown.
- **Turn structure:** the current multi-turn “pressure” script is not a clean habituation test for clarify-first (future work below).

