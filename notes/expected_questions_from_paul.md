# Expected Questions from Paul (Seminar Meeting, Literature Review & Report Draft)

*Prep sheet for the meeting on the seminar report draft (`docs/seminar_report.pdf`) and the slide set
`templates/MIS_seminar_literature_review.pptx` (editorial variant: `..._editorial.pptx`).*
*Each question has a short answer we can give and the evidence behind it. Paper numbers follow the website (P1-P11).*

---

## A. Scope & research question

**1. In one sentence: what is your research question?**
> Does an image policy without explicit object selection form an object set internally, and does that latent kept set pass Discovery, Removal and Consequence like (or better than) SIR's explicit one?

**2. Why not just improve SIR's selector instead of going implicit?**
> ILSE shows every explicit design trades one condition against another: labeled SIR passes C but not D (imposed by annotations), closing its leaks costs success (CALVIN 2.12 -> 1.62), and the label-free selector that passes D and R falls below random. An SAE readout leaves the policy untouched, so it costs no success and passes D by construction. The price is that we must prove the readout is what the policy uses.

**3. Isn't Discovery trivially satisfied? Then why mention it?**
> Yes, for the annotation-list reading, because the image policy never sees labels. We still test whether emergent features align with task-relevant objects above a permutation baseline; "passes by construction" only means nothing was imposed, not that the features are object-like.

**4. What would a negative result look like, and is that still a result?**
> Two likely negatives: (a) spliced fidelity collapses (as for several OpenVLA layers in P1), so layer4 is not interpretable; (b) latents do not stay inside object masks, so the policy perceives parts/regions, not objects. Both answer the question "does it form an object set?" with a measured no.

## B. Paper selection

**5. Why these 11 papers? Why so many LLM papers?**
> Four families map to the pipeline: SAE design (P3, P5, P6), causal use of SAE features (P4), spatial vision SAEs (P7-P11), SAEs in robot policies (P1, P2). LLM papers are where the SAE methods were developed; we cite them for the recipe and the error-term/attribution machinery, not for results.

**6. Which paper is closest to what you will actually do?**
> Concept-SAE (P7): the only spatial SAE on ResNet-18 that writes edited features back into the network. For the causal tests, P8 (ConvNeXt 7x7 pre-GAP) and P1 (closed-loop VLA splicing).

**7. P2 has no object grounding and no CNN. Why is it in?**
> Method only: a mean-pooled SAE cut pi0.5 success from 89.9 % to 3.3 % (supports tapping before GAP), single-feature ablation had no effect on 28-92 % of concept/task pairs (supports set ablations), and its residual write-back h + W_dec(z_new - z) is the edit we plan to use.

**8. Did you read the papers in full, including appendices?**
> Be honest about the status per paper. The report uses only claims we can point to in each paper; open point: second pass over appendices of P1, P7, P8 before the final version.

## C. Method details he will probe

**9. Why layer4 and not layer3? 4x4 is very coarse.**
> layer4 is the last spatial map before GAP, i.e. what the action head actually receives. P7 warns that deep ResNet layers are spatially fused, so we record layer3 (8x8x256) too and fall back if layer4 latents do not stay inside masks. Our first question to him is which to prioritize.

**10. Why masks instead of bounding boxes?**
> RoboCasa stores exact per-object, per-camera masks. A box around a thin or diagonal object (handle, drawer front) is mostly background. Masks remove label noise; they do not fix spatial fusion.

**11. TopK, BatchTopK or JumpReLU, which one and why?**
> Start with TopK + AuxK (P3) as the robust baseline. A fixed k forces empty background cells to fire as many latents as cluttered ones, so BatchTopK (P5) is the expected upgrade. JumpReLU (P6) has per-feature thresholds, which avoids slot competition, the SAE analogue of ILSE's survivor distortion. We compare at matched L0 and choose width/sparsity with P9's cone metrics.

**12. What is your fidelity criterion? How much drop in success is acceptable?**
> Open, this is a question for him. Proposal: spliced success relative to the unmodified policy, with and without the error term, over the same scenes; we do not interpret a layer below an agreed threshold.

**13. How exactly do you do Removal? Zero ablation? Mean ablation?**
> Zero the latents grounded to excluded objects in every cell their mask covers, write back as a residual delta, compare the action with the constructed input (ILSE's R-C test). P4 compares zero vs. mean ablation; we report both. Variant with the error term also masked for excluded cells as the strict reading.

**14. The error term: doesn't it leak excluded objects back in?**
> Yes, that is exactly our point in Sec. 6 (finding 2). epsilon is computed from the full activation, so it is a presence/value leak in ILSE's terms. Hence two Removal variants: epsilon kept (effect of the edit) and epsilon masked for excluded cells (strict).

**15. What is your random baseline for Consequence?**
> Matched random sets of live latents (same size and activation mass) and random image regions (P8: feature-region blur 22.0 % flips vs. 4.5 % for random regions; P1: random-alive-latent baseline).

**16. How do you compare with SIR when the ResNet does not see the instruction?**
> layer4 is language-blind in SIR's image baseline; language enters only in the action head. So our latent kept set is a visual inventory; "use" must come from attribution through the action head (P4) and closed-loop ablation. Agreement with SIR's kept set means the same objects, not the same mechanism.

**17. Two cameras: one SAE or two?**
> Per-camera SAEs as baseline, ground each camera separately (an object can be visible in one view only). A universal SAE across views (P11) is an optional extension; camera pose randomization may break spatial correspondence.

**18. Which checkpoint and which tasks?**
> We want to reuse the trained image-only policy (12.93 % mean over 24 tasks in `SIR_Model/robocasa_results.md`). Ask him which tasks; note that the 8 PnP tasks are at 0 % for every method, so they cannot show a success drop.

## D. Report & logistics

**19. The guideline says LaTeX. Why is this an HTML-rendered PDF?**
> It is a content draft; it moves into the IRL LaTeX template next (on the next-steps slide).

**20. How do you split the 6+ pages between the two of you?**
> Prepare a concrete split before the meeting. Candidate by paper ownership on the website: Allen covers SAE design and hierarchy/multi-view (P5, P6, P9, P10, P11, Sec. 2.1 and parts of Sec. 4); Luca covers explicit route, robot-policy SAEs and spatial CNN grounding (SIR/ILSE, P1, P7, P8, Sec. 3, 5); shared: intro, discussion, blueprint.

**21. Is a literature-only seminar report what he expects?**
> The seminar page says "theory, survey & blueprint only"; confirm with him, since the Praktikum report will carry the experiments.

**22. What is the timeline until the final talk?**
> Dec 12-23: taxonomy and outline sign-off; Jan 7-21: full draft in LaTeX with figures; Jan 22-Feb: final report and 20-minute talk (10 min each).

---

### Numbers to have ready
| Fact | Value | Source |
|---|---|---|
| SIR vs. image-only, RoboCasa 24-task mean | 16.60 % vs. 12.93 % | `SIR_Model/robocasa_results.md` |
| Cost of closing SIR's leaks (CALVIN) | 2.12 -> 1.62, up to 24 % relative | ILSE |
| Share of that drop recovered by reversing R2 only | 0.44 of 0.51 | ILSE |
| Spliced OpenVLA success at several layers | near 0 % despite good MSE | P1 |
| Mean-pooled SAE on pi0.5 | 89.9 % -> 3.3 % | P2 |
| Single-feature ablation without effect | 28-92 % of concept/task pairs | P2 |
| Region blur vs. random region vs. single feature | 22.0 % vs. 4.5 % vs. 0 flips | P8 |
| Concept-SAE localization ratio | ~1.4 vs. 1.0 (CEM) | P7 |
| TopK dead latents | up to 90 % -> ~7 % | P3 |
| Our tap shapes (128x128 input) | layer4 4x4x512, layer3 8x8x256 | ResNet-18 strides |
