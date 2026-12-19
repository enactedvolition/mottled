# Outreach

Who to send [`overview.md`](overview.md) and issue
[#74](https://github.com/enactedvolition/mottled/issues/74) to, and why each.
Everyone here has public, named work on SAEs, activation patching or lenses
that a finding in the post touches. The ask is #74's five questions, not an
endorsement.

| # | Person | Why them |
|---|---|---|
| 1 | Joseph Bloom | Trained the GPT-2 small residual SAEs (`jbloom/GPT2-Small-SAEs-Reformatted`) that the preprocessing trap was measured on, and started SAELens. |
| 2 | David Chanin | Maintains SAELens, where a fit check or a processing warning on load would sit. |
| 3 | Neel Nanda | Created TransformerLens, whose weight processing is the variable in the trap. Leads the mechanistic interpretability team at Google DeepMind (Gemma Scope). |
| 4 | Bryce Meyer | Maintains TransformerLens, with Jonah Larson (per its README). **Unsure:** whether he owns the `TransformerBridge` default that stopped processing weights in 4.x. Check the 4.0 release notes before writing. |
| 5 | Johnny Lin | Built Neuronpedia, which hosts feature dashboards for these SAEs; its readers are the ones who would apply them to raw captures. |
| 6 | Callum McDougall | Wrote the ARENA interpretability curriculum and `sae_vis`; ARENA is where many people first apply a public SAE. |
| 7 | Stefan Heimersheim | Co-wrote "How to use and interpret activation patching" with Neel Nanda; experiment 2 is a patching design. |
| 8 | Fred Zhang | First author of "Towards Best Practices of Activation Patching in Language Models" (with Neel Nanda). |
| 9 | Nora Belrose | First author of the tuned lens paper. Experiment 2 tests that lens's patch predictiveness, and found its published GPT-2 lens records a different base-model revision (`e7da7f22…` vs `607a30d7…`). |
| 10 | Jaden Fiotto-Kaufman | Leads NNsight, one of the three references in `mottled parity`. |

Not padded: all ten have the public work named above. The one row marked
unsure is about which part of TransformerLens Bryce Meyer owns, not about
whether he works on it.

Not on the list: anyone whose SAE or patching work I could not name from a
paper, repo or release. "The community" is not a recipient.

## Reversal post: outline only

The study is the relation-compatibility transplant study
([portability.html](https://enactedvolition.github.io/portability.html)).
Manus AI, an autonomous agent, designed and ran it against Mottled at commit
`f244c6e`, using the unmodified `capture.HookCapture` and
`capture.logit_lens`. Every number below is from that page.

1. **The prediction, as registered.** H2: in a final-token residual
   transplant on Qwen2.5-0.5B-Instruct, a donor from the same factual
   relation transfers better than one from an unrelated relation. Quote the
   registration and its date, so a reader can check the order of events.
2. **The instrument checked first.** The first validation run was stopped
   and kept on record. BF16 batch-shape numerics made a batch-size-1 state
   differ from a batch-size-4 self-overwrite by up to 0.25 logits. After the
   move to batch size 1, all four identity checks read 0.0000. That shows
   the instrument is consistent. It says nothing about whether the result
   generalizes.
3. **It came out backwards.** Same − unrelated mid-band transfer efficiency
   was −0.290 [−0.363, −0.224], paired sign-flip p = 3.05×10⁻⁵, over 32
   directional transplants (16 pairs, 8 relations). Unrelated donors scored
   0.327 against 0.037.
4. **The controls built to kill it.** The raw logit shift (no division by
   a ceiling) gave −7.47. Distance rematching gave −0.168, norm rescaling
   −0.252, and leave-one-relation-out −0.309 to −0.271. Every row is
   negative.
5. **What it does not show.** H1 (decoding precedes control) is not
   formally supported under its own gate. The study's own ladder gives 72%
   for the statistical claim, 38% for the mechanistic story and 18% for
   scale. One alternative survives: same-relation states sit closer in
   hidden space, so the transplant changes less. There is no independent
   replication.
6. **What publishing it cost.** The headline is that the tool's first
   external user got the opposite of what they predicted, and that the
   finding comes from an agent, not a lab. A critic can read it as
   unreliable on both counts.
7. **What publishing it bought.** A preregistration is checkable only if a
   reversal gets published as prominently as a confirmation would. The
   failed first run is kept, not deleted. The site's evidence ledger states
   the result as "single study, unreplicated" right next to the number.
8. **What would change the conclusion.** The page's falsifiers: a fresh
   hashed CounterFact frame, Qwen2.5-1.5B/7B or Qwen3-8B, token-mass gating,
   locality checks. Say which of these is planned and which is not.
