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

**Assumption to confirm before drafting:** the reversal is the
introspection run (`experiments/README.md`, *Result of the registered
run*). Registered H1 was about *identifying* a written concept. The trained
model localized it (0.954) and did not identify it (answered "D" to every
item). Confirm that run is the one meant, and who ran it on what code,
before any sentence claims "an agent ran it on unmodified code".

1. **The prediction, as registered.** Quote H1 and the decision rule from
   the commit that registered them, with that commit's hash and date, so a
   reader can check the order of events.
2. **The run.** Who ran it, on which commit, on what hardware (Intel Arc
   140V, bfloat16, 12,586 s). Whether the code changed between registration
   and run: the *Deviations* section, verbatim.
3. **What came out.** The table. H1 not supported. Identification collapsed
   to one letter. Localization learned, and direction-specific against a
   norm-matched random vector (+0.539 [+0.468, +0.610]).
4. **Why "backwards" is the right word, and where it is not.** The model
   learned the half of the task the hypothesis did not care about. It is not
   a reversed sign on the registered contrast; the contrast was zero.
5. **The follow-up.** The workspace run, also registered, also null
   (+0.009 [−0.031, +0.048]), and "neither" of its registered
   interpretations.
6. **What publishing it cost.** The result a reader remembers is a null. The
   caveats (4× strength, one seed, shared structure in the directions) give
   a critic everything. No positive headline to lead the post with.
7. **What publishing it bought.** The pre-registration is checkable only if
   a failure under it gets published as prominently as a success would. The
   lens experiment's support (section 2 of the overview) is credible partly
   because this one was published.
8. **What would change the conclusion.** Identification-only training, a
   lower strength, a second seed, a second model. Name which of these is
   planned and which is not.
