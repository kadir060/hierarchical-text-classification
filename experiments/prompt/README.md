# Matched prompt study · development protocol

Run `python -m experiments.prompt.build` from the project root with the [audited archive](../smoke/six/README.md) and processed datasets. Upload only the generated private `results/HiEPS_prompt_V0_V4.ipynb` to Colab. Select A100 BF16 and run all. Authorize Drive. Do not distribute the embedded texts. The notebook needs no GitHub credentials. Resume with the same notebook and runtime versions. Per-call checkpoints and the final ZIP live under MyDrive/HiEPS/prompts-<tag>. A rerun reuses completed calls. The final ZIP includes raw responses, run metadata, calls.csv and summary.csv. Keep the ZIP outside Git.

## Selection frozen before new generations

The [manifest](manifest.csv) indexes calls by dataset, zero-based smoke document index, strategy and zero-based call index. Each menu and text was recovered from local taxonomies and the stored prompt and text hashes. The parent strategies use only the first root decision. Flatten targets are endpoint IDs. Other non-parent targets are full path codes. The choice of gold target is used for stratification and scoring only. The model sees the original candidate set including its distractors. WOS is excluded because the original name-based protocol does not use P/N codes.

| Split | Target present | Target absent |
|---|---:|---:|
| DergiPark TR | 14 | 10 |
| DergiPark EN | 14 | 10 |
| DBpedia | 8 | 0 |
| Amazon | 8 | 0 |
| Interpress | 8 | 0 |

Each DergiPark language uses the same article and strategy rotation. For each of ten articles use a non-parent strategy, choosing its largest positive menu and the closest-size negative menu with at least two options. Add four first-stage parent calls per language. Each control dataset uses one positive per strategy on documents 0 through 7. Ties use logged order. No selection on the old model's success. Menus range from 6 to 546 choices. This is purposive sampling with repeated documents, not 72 independent articles. Negative menus lack the annotated target, but another label can still be semantically relevant. The bilingual menus may differ because token lengths affect chunking.

## Controlled comparisons

Every call is regenerated five times, once per protocol, with the archived call seed, the same text and menu, pinned Qwen2.5-14B-Instruct revision, BF16 and temperature 0.5. A fixed shuffle (42) interleaves 360 jobs. The notebook never runs the entire adaptive pipeline. Replaying fixed menus holds earlier model-dependent routing constant.

| Variant | Change | Generation cap |
|---|---|---:|
| V0 | Original two user messages | 1000 |
| V1 | One user message with document, options and final task, suppress summaries | 1000 |
| V2 | Same content with role instruction in system message | 1000 |
| V3 | System role plus JSON array contract, up to one or five distinct codes, or ["NONE"] | 64 |
| V4 | V3 with menu-specific token prefix masking | 64 |

V0 versus V1 changes several instructions at once. V2 versus V3 changes both format and output budget. V3 versus V4 isolates masking. Decoding time includes V4 mask setup but excludes model loading, input tokenization and Drive writes. Reference matches apply only to V0. See the [reported GPU summary](colab_summary.csv).

## Interpretation

Read format compliance separately from target hit on positive menus and explicit NONE on negatives. Strict success combines format and the appropriate decision. For positive calls the lenient hit uses the first accepted code for single-answer calls or inclusion for multi-answer calls, even in prose. Inspect top1 and mean_selected so long lists do not look artificially good. False NONE counts explicit abstentions only. No accepted code includes prose and NONE. Blank rates have no eligible examples. Report paired differences within strategy, language and menu polarity. Do not equate these metrics with document Micro-F1. Check V0 raw hash agreement before interpreting changes.

The local dry run tested a complete 360-job simulation and restart. Token-mask tests used the pinned Qwen tokenizer and 720 randomly sampled valid token continuations. This tests syntax, not semantic accuracy. See [research log](../../docs/research_log.md).

See the [verified paired analysis and decision notes](analysis/README.md).

## End-to-end V4 versus Hybrid smoke protocol

Run `python notebooks/build_compare.py` from the repository root with six processed releases. Upload only the private results/HiEPS_V4_Hybrid_smoke_10.ipynb to Colab. Select a fresh A100 runtime, run all and authorize Drive. The versioned output is MyDrive/HiEPS/compare-8aff624bf8ac.zip for the original private smoke bundle. A partial ZIP and errors.json indicate incomplete datasets. Re-run the same notebook with the same runtime versions to reuse saved calls. A different package fingerprint creates a separate experiment.

Both arms use the same eight strategies, generic code menus, 8192-token context, 64-token generation cap, pinned Qwen2.5-14B BF16 model, temperature 0.5 and seeds derived from document ID, strategy and call index. V4 applies the grammar everywhere. Hybrid shares V4 single-answer calls but runs path_all, flatten_all and parent_all independently using V3. The raw generated strings enter the same permissive menu-code parser as the prompt pilot. Malformed V3 arrays are flagged and any listed codes recovered in order. There is no silent retry. Multi-answer five-code limits apply per menu, not across merged chunks. Document order alternates which arm runs first. Parent routes can diverge after the first decision. The legacy WOS name baseline remains unchanged and is not reused here. Its scores cannot isolate the effect of masking relative to the new ID prompts.

Compare path_valid rows by dataset in summary.csv. Primary endpoints are document Micro-F1, exact paths and generation seconds, with validity, abstentions, malformed calls and token use as diagnostics. Each arm includes shared calls at their recorded cost. Majority and path_valid repeat each arm's resource totals. Do not add those rows. unique_cost.csv counts each distinct generation once across both arms including resumed work. Times exclude model loading, prompt tokenization and Drive I/O. Per-document predictions.json entries link to raw call files by call_ids under the SHA-256 of document ID within each dataset. Ten paired DergiPark abstracts appear in both languages. These are development examples used in prior method selection.

## Paired smoke results

See the [verified V4 and Hybrid comparison](comparison/README.md) for per-document outcomes, routing diagnostics, runtime accounting and pilot controls.
