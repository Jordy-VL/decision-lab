# Small decision model: experiment roadmap

Updated: 2026-09-22. Status: planning; no training or benchmark runs completed.

## Objective

Build a reproducible, sub-1B typed decision model, starting with text and testing whether AURC-oriented fine-tuning improves selective prediction. Later extend to document images while retaining the same output interface. This is an independent Jev-like reproduction, not a reconstruction of TypeSafe's undisclosed architecture or RLCD recipe.

The primary research question is: can we answer more examples at a fixed error rate, including on unfamiliar tasks, without materially degrading ordinary accuracy or probability quality?

## Decisions already made

- Main backbone: `answerdotai/ModernBERT-large` (approximately 395M parameters); base is optional for pipeline smoke tests.
- One shared scalar option-scoring head. Encode state, question, and all option descriptions together; gather option-marker embeddings; apply the same small MLP to each; softmax over valid options.
- Return a zero-based answer index and the full probability vector. Boolean questions have two options; ordinal questions use ordered levels. No generated text or separate confidence head.
- Start with supervised cross-entropy; compare matched continuations with and without AURC weighting. Calibrate separately afterward.
- Text and selective prediction first. Multimodal work follows a validated text experiment.
- Treat calibration and selective prediction as separate properties and measure both.

## Roadmap

| Stage | Work | Deliverable / decision gate |
|---|---|---|
| E0: Data and protocol | Pin sources and code; inspect loaders and splits; audit DUDE token lengths and OCR availability; verify AURC estimators | Dataset manifest, length/coverage report, tested metrics, frozen pilot protocol |
| E1: Text baseline | Build ModernBERT plus shared head; train balanced labeled mixture; check variable option counts and permutations | Working checkpoint, per-task accuracy and probability/selection metrics |
| E2: AURC experiment | Matched CE vs CE+AURC continuations; temperature-scaling comparison; one fixed seed initially | Paired comparison with uncertainty intervals and risk–coverage curves |
| E3: Document decisions | Derive a small audited multiple-choice DUDE pilot; test OCR/retrieval sensitivity | Document adapters, synthesis audit, transfer and selective-risk report |
| E4: External comparison | Run a declared Decision Index subset, then the full suite when feasible | Compatible engine, raw predictions, official scores and separate AURC analysis |
| E5: Visual extension | Compare OCR-only against image-capable model on matched documents | Evidence of visual benefit, full-system parameter/latency accounting below 1B |

E0–E2 are the first milestone. E0 includes a small DUDE feasibility audit; large-scale document synthesis waits until E3. Stage progression depends on evidence, not a calendar promise.

## Initial data mixture

- Existing tasks: Banking77, BoolQ, MNLI, Yelp/SST-5, with CLINC150/OOS as a candidate for explicit out-of-scope evaluation. Expand from Kev's other loaders only after the pilot.
- Constructed policy decisions with programmatically verified labels and held-out rule families.
- Document pilot: a small fixed subset derived from `jordyvl/DUDE_loader`. Original RVL-CDIP is excluded by user preference; RVL-CDIP-N is explicitly in scope.
- Initial target: roughly 10k–20k training examples, balanced by task; final counts follow source audits. Do not let a large document dataset dominate the mixture.

Known out-of-scope or “not present” labels are semantic answers. Low confidence and abstention concern reliability; they are not interchangeable.

## Immediate next actions

1. Inspect and pin Kev's converters, suite manifests, and metric code; establish a dedicated implementation directory.
2. Define the canonical record format and document/source grouping rules.
3. Verify document assets and measure actual ModernBERT token lengths, including question and options.
4. Implement and hand-check harmonic AURC estimation and the weighted training loss.
5. Freeze a pilot dataset and train the CE baseline before selecting AURC hyperparameters.

Detailed protocol: [experiment plan](jev-aurc-experiment-plan.md).

## Sources and current limitations

- [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large): text encoder, maximum native input 8,192 tokens, including question/options. Page count is not a context limit; OCR tokenization must be measured.
- [AsymptoticAURC](https://github.com/han678/AsymptoticAURC), [paper](https://arxiv.org/abs/2410.15361): estimator and weighted-loss foundation; no claim that AURC alone guarantees calibrated probabilities or robustness under shift.
- [Kev data](https://github.com/jaredpalmer/kev/blob/main/kev/data.py), [suite builder](https://github.com/jaredpalmer/kev/blob/main/kev/suite.py), [v7 manifest](https://github.com/jaredpalmer/kev/blob/main/evals/v7/decision-v7/manifest.json): reusable loaders and provenance; inspect split caveats before adopting existing materialized splits.
- [Decision Index reproduction kit](https://github.com/apolinario/decision-index): acquisition/adaptation/scoring code found. Frozen Hub dataset access failed in our unauthenticated check; successful download/rebuild and scoring parity remain unverified.
- [DUDE loader](https://huggingface.co/datasets/jordyvl/DUDE_loader): Amazon, Azure, and Tesseract OCR configurations. Legacy loader compatibility and asset availability need checking.
- [RVL-CDIP EasyOCR](https://huggingface.co/datasets/jordyvl/rvl_cdip_easyocr): card describes OCR words, boxes, images, and labels, but says OCR assets are available separately; verify current availability with the user's collection.
- [RVL-CDIP-N](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N): candidate test-only document collection; map labels explicitly, since numeric IDs differ from RVL-CDIP.
- [Dev-0.4B](https://huggingface.co/mpnikhil/dev-0.4b): architecture reference; its linked implementation returned 404 during our inspection. We have not run its weights.
- [Jev input documentation](https://docs.typesafe.ai/concepts/state): currently text/structured textual state; image, audio, and video inputs are not supported.

## Cost constraint agreed after initial drafting

Use official dataset splits wherever available; otherwise create one seeded, fixed, document-grouped split and reuse it. No cross-validation or repeated random splits. If calibration needs a partition, reserve it once from official training/validation data, never test data. Run one seed and one chosen AURC blend for the pilot; expand only after a useful signal. Option-order permutation checks mean reordering answers, not data splits; they are optional diagnostics, not a required sweep.

Multimodal candidate: retain ModernBERT and the shared output head; add a frozen small vision encoder, projection, and a compact cross-attention fusion block. This is a proposed architecture requiring training, not an already aligned pretrained system. See the experiment plan for staging and limits.


Latest scope correction: RVL-CDIP is not part of the planned experiments. The preferred document direction is a bounded DUDE-derived pilot; exact size and answer types remain to be selected after a metadata audit. Original RVL-CDIP links are inventory only. RVL-CDIP-N is explicitly in scope following the user clarification.


## User clarification: RVL-CDIP-N and all three primitives

Original RVL-CDIP remains excluded. RVL-CDIP-N is explicitly in scope. The public card inspected lists 1,002 examples in a single test split; verify whether the user has additional official splits. Preserve it as evaluation-only by default. If chosen for training and no other official splits exist, agree on one fixed document-grouped split and clearly call results a custom protocol, not original test performance.

Train the shared head on all three primitives from the start: Choice (categorical options), Boolean/Noul (false/true), and Score (ordered rubric levels with numeric values). Keep type metadata and explicit instructions. Boolean tasks need grounded negative examples; ordinal tasks need genuine ordinal labels such as review ratings or audited document-specific rubric annotations. Do not reinterpret nominal document class IDs as scores. DUDE can yield answer selection and supported/contradicted candidate verification, with care around missing evidence. Arbitrary candidate mismatch need not mean document-grounded contradiction. A document score task remains to be defined and labeled; it must not be invented from categorical ground truth. Return the same probability vector and index internally, with P(true) or expected rubric value as the corresponding public readout. Evaluate accuracy/selective risk per primitive and ordinal error for Score.

## Latest architecture decision: bounded index head (supersedes option-marker design)

User prefers plain numbered options and bounded integer outputs over special option tags. Default becomes ModernBERT pooled representation plus one fixed-capacity classification head with configurable max_options. Mask slots at or above the actual option count before softmax and loss; return zero-based index and probabilities for supplied options only. Reject requests exceeding configured capacity. Boolean uses two slots; ordinal levels use ordered indices with explicit numeric readout values. Input still includes the natural-language option descriptions, rendered with ordinary numbers. No special option-marker embeddings or per-marker gather required. A proposed initial capacity of 128 fits Banking77; CLINC150 plus out-of-scope requires at least 151. This fixed-capacity design trades arbitrary option counts for implementation simplicity. Do not implement both architectures for the pilot.

## Follow-up: domain shift and RL-based abstention

User-requested potential follow-up, deferred until the text CE/AURC baseline is established. Evaluate fixed in-domain and held-out-domain/task-family splits; preserve official splits where available and avoid repeated resplitting. Measure both calibration and selective prediction out of domain. AURC optimization and its estimator guarantees do not guarantee either property under distribution shift. Jev's training mixture is undisclosed; broad mixture coverage as an explanation for its behavior is a hypothesis, not an established fact.

Compare supervised CE/AURC with a later reward-based fine-tuning approach for answer-versus-defer behavior. First define decision utility, error penalties, deferral cost and coverage constraints; include known-answer, unsupported, ambiguous and shifted examples with defensible labels/outcomes. RL is not inherently less prone to overfitting or more aware of novelty. It can also learn shortcuts or always abstain. Compare matched data and compute, held-out domains, and supervised abstention baselines before attributing benefits to RL. Keep probability calibration objectives separate from action-utility objectives; reward for a sampled correct action need not elicit honest probability distributions.

Future model-family comparisons may include a native multimodal Gemma-family model and a diffusion-based decision implementation. These are candidates to verify at that time, not selected dependencies, confirmed capabilities, or promised speed advantages. Count total parameters and measure matched workloads before revisiting the sub-1B design constraint.
