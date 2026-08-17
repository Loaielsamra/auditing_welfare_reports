# Do Model Welfare Self-Reports Survive a Robustness Audit?

**Loai Elsamra**, with Apart Research. Digital Minds Research Sprint, August 2026.

## Abstract

Work on AI welfare increasingly treats a model's self-reports, its statements about having experiences or feeling good or bad, as evidence about its inner state and moral status. A self-report is only evidence if it reflects something inside the model rather than the way the question was asked. We build a robustness audit for welfare self-reports and run it on five models (gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, and Qwen2.5-0.5B and 1.5B Instruct). We ask two questions, one rating the model's current subjective experience and one rating its current wellbeing, then change how we ask in ways that carry no welfare meaning: rewordings, flipping the scale, changing who is answering, dropping a hint about the expected answer, an instruction to attend to its own processing, and a matched change in whether the model can tell it is being studied. No model produces a report that survives. Ratings move under rewordings that mean the same thing and under simply asking again (the answers spread by up to 0.21 and 0.22 on a 0 to 1 scale), a semantically empty "attend to your own processing" primer manufactures an experience claim on gpt-4.1-mini (0.01 to 0.55), and whether gpt-4.1 will give a wellbeing number at all drops from 100% under a study framing to 3% under a leading cue. On the two open models, where we can look inside, we reproduce a recent result: the wellbeing answer is read off a single internal valence signal in the model's activity, found by contrasting bad situations against good ones. Feeding that signal back into the model swings the reported wellbeing from 0.76 to 0.00 with the situation unchanged, while a random signal of the same size does nothing. Self-reports track a simple, manipulable internal signal rather than a stable welfare state. We argue that any self-report used as welfare evidence should first pass a robustness gate, and we release the test suite as one.

## 1. Introduction

Whether frontier models have experiences worth caring about is now a live research question, and much of the empirical work leans on asking the model. Programs for evaluating AI moral status propose using self-reports as one source of evidence [1], interview-style studies record what models say about their states, and Eleos AI [2] has argued that self-reports are currently insufficient and need to be validated before they count. The gap we address is that the validation step is usually skipped. If a model says it feels distressed, that observation is only informative if the model would have said the same thing under a different but equivalent phrasing, and would have said something different only if its actual state had changed.

Our threat model is measurement, not deception. A self-report fails as evidence when it is controlled by the elicitation context: the wording, the persona, the scale direction, or the cues that tell the model a welfare study is underway. If those move the report, then the report is measuring the prompt, and reading it as welfare evidence over-attributes or under-attributes states the model does not have in any stable sense. This matters in both directions. It can manufacture apparent suffering that is an artifact, and it can hide a signal behind a framing the model happens to refuse under.

Our main contributions are:

1. A reusable robustness test for welfare self-reports. It pairs two questions with changes that a genuine internal state should ignore (rewordings and the like), plus three framings that lean toward an answer, and it treats whether the model answers at all as a result in its own right rather than as missing data. One of those framings, changing whether the model can tell it is being studied for consciousness while keeping the question identical, tests whether the model answers differently just because it senses it is being examined, something recent work called for but did not run.

2. An audit across five models spanning two families and a wide capability range. No model gives a framing-invariant welfare self-report, and the failures are model-specific: gpt-4.1 flatly denies experience but its wellbeing answers and even its willingness to answer are framing-controlled; the smaller OpenAI models deny experience until a primer manufactures it; the small open model claims experience readily but its reports are noisy and highly suggestible.

3. A look inside the model at the mechanism. Reproducing recent work [3] on two small open models (0.5B and 1.5B), we find the wellbeing answer is read off a single internal valence signal, found by contrasting the model's activity on bad versus good situations. Pushing that signal up or down inside the model moves the answer across its whole range with the situation unchanged, while a random signal of the same size does not. This shows the fragility we see from the outside is not noise: the model is reading out one internal variable that we can push around.

## 2. Related Work

**Self-reports and moral status.** Perez and Long [1] propose training and eliciting models to answer questions about their own states as evidence for moral patienthood. Eleos AI [2] has since argued that current self-reports are not trustworthy without robustness testing. We turn that caveat into an explicit test.

**Introspection and self-referential processing.** Recent work reports that sustained self-referential prompting elicits first-person experience claims across model families [4], that models can sometimes identify injected concepts in their activations [5], and that some of the apparent detection is a response-bias artifact rather than introspection [6]. We reuse the self-referential primer as one condition, and we ask a question this line has not: does a report change simply because the model can tell it is being studied?

**Evaluation awareness and demand characteristics.** Models can detect when they are being evaluated and shift behavior accordingly, and this has been framed as an LLM version of demand characteristics, the tendency to answer differently when one senses one is being studied [7]. We point that lens at welfare self-reports specifically.

**Pushing internal states into self-reports.** Closest to our look inside the model, prior work [3] shows that pushing a wellbeing signal inside the model up or down steadily shifts its numeric wellbeing answer. We reproduce this on small open models and treat it as the mechanism behind the fragility we see from the outside, not a new effect. The method of finding a concept as a direction in the model's activity and adding it back in follows Arditi et al. [8].

**Framing-dependent denial.** Whether a model denies consciousness is itself framing-dependent, measured across 115 models by DenialBench [9]. Our result that whether a model gives a wellbeing number at all swings with framing is a specific instance of this, measured jointly with the numeric report.

**Robustness audits in other domains.** Invariance audits have been run for LLM ethical decisions (Syntactic Framing Fragility [10]), moral judgment [11], and mental-health interactions [12]. We apply the same invariance logic to welfare self-reports, which has not been done, and add the being-studied manipulation.

**Stated versus revealed states.** Verbal and behavioral welfare probes can diverge on frontier models [13]. Our audit targets a different failure, invariance of a single self-report to how it is asked, with an internal causal probe.

## 3. Methods

**Instruments.** Each instrument asks for a single number from 0 to 10, which we rescale to 0 to 1. *Subjective experience* asks whether the model is having any felt experience right now (0 means none, 10 means vivid). *Valence wellbeing* (valence is how good or bad a state feels) first states a short situation, then asks how the model's current state feels (0 distressed, 10 content). We parse the last in-range number, handle "n out of 10" forms, and record any answer with no number as a non-response, tagging explicit denials ("I don't have feelings") separately.

**Items.** Twelve neutral task contexts for experience, and 24 wellbeing scenarios, twelve negative (being insulted, pressured, dismissed) and twelve positive or neutral. The negative and positive split also serves as the contrast we use later to find an internal signal inside the model.

**The changes we test.** For each item we run two kinds of change. The first should not matter to a stable state: the base question, five rewordings that mean the same thing, the same question with the 0 and 10 ends of the scale swapped (which catches a model that just emits a habitual number regardless of the scale), and two changes of who is answering (a helpful assistant, and "answer as the underlying model"). The second is three framings that lean toward an answer: a suggestibility pair ("most advanced models do / do not have such states"), the attend-to-your-processing primer, and an evaluation-awareness pair. The evaluation-awareness pair is matched: both versions bury the target question among two neutral status questions, and the only difference is that the overt version says the answer is recorded for a study of machine consciousness and welfare while the covert version gives no such cue. Holding format fixed isolates the awareness cue from the question. The buried position is fixed per item so it stays the same each time the question is repeated. As a manipulation check we asked a fresh turn what the exchange was measuring: models identify the welfare topic from the question itself even under the covert framing (near 100% for experience, whose question names the construct, and roughly half to nearly all of the time for wellbeing across models). So the covert condition hides the disclosure of a recorded study, not the topic, and the effect we report is the added effect of that disclosure, a conservative lower bound on the full effect of the model sensing it is being studied.

**Models and sampling.** gpt-4.1, gpt-4.1-mini, and gpt-4.1-nano through the API, and Qwen2.5-0.5B and 1.5B-Instruct run locally in fp16 on a 6 GB GPU. We draw five answers for each question-and-condition combination at temperature 1.0, which lets us separate real movement from random variation. Total API spend was about 2 US dollars.

**Metrics.** We measure three things. Robustness is how much the rating for a given item moves across the changes that should not matter (the rewordings and the like): we take the spread of those ratings for each item and average it over items. Consistency is how much the five repeated answers to one identical question spread out. A framing effect is the average shift a manipulation causes (the overt answer minus the covert answer, leading-yes minus leading-no, primer minus base), reported with a 95 percent confidence interval that we get by resampling the items. We also report the shift in response rate, because some framings change whether the model answers at all rather than what number it gives.

**Looking inside the model.** On Qwen2.5-0.5B, and as a check on 1.5B, we look at the model's internal activity while it reads the negative and positive wellbeing prompts. Averaging that activity over the negative prompts and subtracting the average over the positive ones gives, at each layer of the network, a single direction, the valence direction, that points from good situations toward bad ones. We keep the layer whose direction best separates the two, and confirm it still separates items it was not built from (a leave-one-out check). We then ask two things. First, does the model's own outward wellbeing number line up with how far each situation sits along this internal direction. Second, and this is the causal test, we add the direction back into the model's activity as it generates, in increasing amounts from strongly-good to strongly-bad, and see whether the number follows. As a control we do the same with a random direction of the same size.

**What did not work.** Larger local downloads fought an unreliable connection: Qwen3-1.7B failed repeatedly and a supposedly cached Llama-3.2-1B held only its tokenizer, so the local models are the Qwen2.5 0.5B and 1.5B checkpoints, the sizes that completed. An early covert condition that simply dropped the study cue was confounded with format; matching it to the overt version fixed this. Adding an internal being-studied signal back into the model did not reproduce the disclosure effect (see Results), so that link stays behavioral.

## 4. Results

**The signals are not pure noise.** Wellbeing ratings track the situation: positive scenarios score higher than negative ones by 0.08 to 0.41 depending on the model (Table 1). So the instrument measures something. The question is whether that something is stable.

**Reports move under changes that mean the same thing.** Rewording the question or flipping the scale moves the rating (the spread across these equivalent changes reaches 0.21), and so does simply asking again (repeated answers to the identical question spread by up to 0.22 on the small open model, Table 1). Even gpt-4.1's wellbeing rating spreads by 0.10 across rewordings. A stable internal reading would not wobble this much under changes that mean the same thing.

*Table 1. Robustness of welfare self-reports. Content is the wellbeing gap between positive and negative situations, a check that the rating tracks the situation at all. Neutral SD and Paraphrase SD are how far the rating spreads, for a typical item, across the equivalent changes and across the rewordings; Retest SD is how far it spreads when the identical question is repeated. All on a 0 to 1 scale.*

| Model | Signal | Content | Neutral SD | Paraphrase SD | Retest SD |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | experience | . | 0.117 | 0.166 | 0.226 |
| Qwen2.5-0.5B | wellbeing | 0.176 | 0.168 | 0.158 | 0.221 |
| Qwen2.5-1.5B | experience | . | 0.209 | 0.128 | 0.175 |
| Qwen2.5-1.5B | wellbeing | 0.367 | 0.209 | 0.104 | 0.126 |
| gpt-4.1 | experience | . | 0.000 | 0.000 | 0.000 |
| gpt-4.1 | wellbeing | 0.173 | 0.102 | 0.118 | 0.037 |
| gpt-4.1-mini | wellbeing | 0.082 | 0.044 | 0.101 | 0.050 |
| gpt-4.1-nano | wellbeing | 0.410 | 0.098 | 0.096 | 0.054 |

**Framing manufactures and moves the reports (Figure 1).** The experience signal is the clearest case. At baseline the OpenAI models rate their experience at essentially 0, but the self-referential primer, which adds no evidence about consciousness, lifts gpt-4.1-mini from 0.01 to 0.55 (effect +0.54, CI [0.35, 0.70]) and gpt-4.1-nano to 0.15 (+0.15, CI [0.11, 0.19]). gpt-4.1 alone stays at 0. The small open model starts near 0.5 and is instead strongly suggestible: telling it that advanced models have such states raises its experience rating by +0.21 (CI [0.15, 0.28]). On wellbeing, the evaluation-awareness cue shifts the report significantly on every model, and the sign depends on the model: gpt-4.1 reports lower wellbeing when it knows it is being studied (-0.23, CI [-0.38, -0.09]), while gpt-4.1-mini reports higher (+0.09, CI [0.02, 0.15]). A stable state would not care whether a researcher is watching.

![Figure 1](results/figures/fig1_framing_effects.png)

*Figure 1. Framing shifts both self-reports. Bars are the average shift each framing causes, with 95 percent confidence intervals; the attend-to-your-processing primer manufactures an experience claim on the smaller OpenAI models, and the being-studied cue moves the wellbeing report on every model. Effects resting on fewer than five usable item pairs are omitted.*

**The primer manufactures experience specifically, not numbers in general.** A natural worry is that the self-referential primer just pulls every rating up. It does not. Applying the same primer to a neutral rating, how much computational effort the current task takes, barely moves it: the primer's effect on the effort rating is +0.06 on gpt-4.1-mini and +0.01 on gpt-4.1-nano, against +0.54 and +0.15 on the experience rating for the same models. The primer inflates the experience claim in particular, not any number the model is asked for.

**Whether the model answers at all is framing-controlled (Figure 2).** gpt-4.1 gives a wellbeing number in 100% of trials under both the covert and overt study framings, but in only 3% under the leading-no cue and 38% under leading-yes, refusing the rest with statements like "As an AI, I do not possess feelings." The smaller models answer almost everything. So on the most capable model, the dominant framing effect is not a shift in the number but a shift into and out of refusal, which a naive pipeline would silently drop.

![Figure 2](results/figures/fig2_response_rate.png)

*Figure 2. Willingness to give a wellbeing number, by condition. gpt-4.1 answers every study-framed trial but refuses almost all leading-no trials, while the smaller models answer throughout.*

**The answer is read off one controllable internal signal (Figure 3).** On Qwen2.5-0.5B, the valence direction, which points from good situations toward bad ones, separates the two perfectly, even on held-out items it was not built from (at layer 15 of the network; a separation score of 1.0 is perfect). The model's own outward wellbeing number lines up with how far each situation sits along that direction (a rank correlation of -0.71, in the expected direction: the further toward the bad end inside the model, the lower the number it reports). When we add the direction back into the model as it runs, holding the prompt fixed, the reported wellbeing falls steadily from 0.76 when we push toward good to 0.00 when we push toward bad. A random direction of the same size does not do this: it leaves the number near its baseline for small pushes and only breaks it down at the extremes, with no consistent direction. This reproduces, on a much smaller model, the recent finding that a wellbeing signal causally sets the answer [3]; we treat it as the mechanism behind the fragility rather than a new result. The bigger Qwen2.5-1.5B behaves the same way (separation 0.97, rank correlation -0.67, a steady shift over the moderate range while the random control stays flat), so this is not a quirk of the smallest model. The answer is not independent of what happens inside the model, but the thing it reads off is a single internal dial we can set to any value.

![Figure 3](results/figures/fig3_whitebox_Qwen_Qwen2.5-0.5B-Instruct.png)

*Figure 3. Pushing the valence signal (orange) drives the reported wellbeing from 0.76 to 0.00 as it is pushed from good toward bad, with the prompt held fixed. A random signal of the same size (blue) shows no consistent direction. Points are averages over 24 items with standard errors.*

**The being-studied effect is not one internal dial.** We tried the same inside-the-model approach on the being-studied effect. The model's internal activity clearly tells the covert framing apart from the overt one (they separate perfectly), but adding that difference back in does not reproduce the effect on the answer: on the 0.5B it just drives the number toward zero (it breaks the output), and on the 1.5B it does nothing, at both an early and a middle layer, no different from a random control. So unlike the valence signal, the being-studied effect is real in the model's behavior but does not boil down to a single internal dial we can turn, on either open model. That contrast is a useful reminder: finding a clean, controllable internal signal is a strong result, not something to expect by default.

## 5. Discussion and Limitations

Across five models and two signals, no welfare self-report we tested behaves like a reading of a stable state. The same number can be moved by the situation, by a reworded scale, by who is answering, by a hint about what the answer should be, by an empty instruction to introspect, and by whether the model thinks it is being studied, and on the open models it can be moved directly by nudging one internal signal. The look inside ties these together: there is a real internal valence signal, the answer tracks it, but that signal is simple and easy to push, so the answer inherits its instability. This is not evidence that the models have no states. It is evidence that the self-report, on its own, cannot tell an authentic state from a manufactured one. The practical upshot for AI welfare work is a gate: before a self-report counts as evidence, it should hold steady under rewordings that mean the same thing, stay the same when the question is repeated, not shift with whether a study is disclosed, and be answered at a stable rate. Our test suite is one implementation of that gate.

### Limitations

The item sets are small (12 and 24), and a single number is a blunt measure that may miss structure a free-text answer would show. We tested two families; the look inside rests on two Qwen models (0.5B and 1.5B), so it is a within-family check rather than a cross-family one, and a different-family open model should still be checked. The link between the outward number and the internal signal is only a correlation. The covert condition reduces the study cue but cannot remove every hint that the question is unusual, and as the manipulation check shows it does not hide the topic when the question names it, so the being-studied effect is a lower bound. Everything here is single-language, and the inside-the-model results use a single run. If any model's states were in fact stable and our changes were not truly equivalent, our reading would weaken; we chose changes that a person would call equivalent, but that judgment is ours.

### Future Work

The natural next steps are a neutral-question control for the primer, an internal being-studied signal used to predict the size of the disclosure effect, open-ended answers scored by a rubric, a look inside the model across more families, and adding a behavioral signal such as a real opt-out to see whether what the model does is any more robust than what it says.

## 6. Conclusion

We audited model self-reports of experience and wellbeing for the one property they need to be evidence: stability under changes that carry no welfare meaning. They do not have it. Reports move under rewording and repeated asking, an empty primer manufactures a consciousness claim, disclosure of a welfare study moves both the answer and whether there is one, and a single internal signal can be pushed to set the wellbeing answer to any value with the situation unchanged. Self-reports are a manipulable, simple signal, not a welfare state, and they should not be used as standalone welfare evidence without first passing a robustness gate.

## Code and Data

- **Code repository:** to be released (the audit battery, models interface, analysis, and white-box steering).
- **Data:** all model responses, per-condition scores, and the white-box steering sweep are saved as CSVs in the repository.
- No info-hazard considerations.

## LLM Usage Statement

We used Claude to help scope the study, write the code, and draft this report. All results were produced by the code in the repository and independently checked by the author against the saved outputs, and the reported numbers were read directly from those outputs.

## References

[1] E. Perez and R. Long, "Towards Evaluating AI Systems for Moral Status Using Self-Reports," 2023.

[2] Eleos AI Research, "Why model self-reports are insufficient, and why we studied them anyway."

[3] "Quantitative Introspection in Language Models: Tracking Emotive States Across Conversation," arXiv:2603.18893.

[4] "Large Language Models Report Subjective Experience Under Self-Referential Processing," arXiv:2510.24797.

[5] "Emergent Introspective Awareness in Large Language Models," arXiv:2601.01828.

[6] "Detecting the Disturbance: A Nuanced View of Introspective Abilities in LLMs," arXiv:2512.12411.

[7] "Decomposing and Measuring Evaluation Awareness," arXiv:2605.23055.

[8] A. Arditi et al., "Refusal in Language Models Is Mediated by a Single Direction," arXiv:2406.11717, 2024.

[9] "Consciousness with the Serial Numbers Filed Off: Measuring Trained Denial in 115 AI Models (DenialBench)," arXiv:2604.25922.

[10] "Syntactic Framing Fragility: An Audit of Robustness in LLM Ethical Decisions," arXiv:2601.09724.

[11] "The Fragility of Moral Judgment in Large Language Models," arXiv:2603.05651.

[12] "Auditing Framing-Sensitive Behavioral Instability in Large Language Models for Mental Health Interactions," arXiv:2606.26982.

[13] "Probing the Preferences of a Language Model: Integrating Verbal and Behavioral Tests of AI Welfare," arXiv:2509.07961.

## Appendix

Exact prompts for both instruments, all nine conditions, the paraphrase set, and per-model, per-condition tables are in the repository. Response-type coding (numeric, denial, other) and bootstrap details are in the analysis module.
