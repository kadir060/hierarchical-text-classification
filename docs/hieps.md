# HiEPS inference

The classifier takes a shared TaxonomyManager and a document's features. No gold labels enter prompts. The CLI executes all eight strategies for every document, with no adaptive policy. Use Python 3.11+ from the project root. Install PyTorch for the target machine and the optional dependencies below in a separate environment for GPU work.

```bash
python -m pip install torch transformers==4.57.3 'accelerate>=1,<2' numpy
python -m htc.methods.hieps data/processed/wos --split smoke_10 --out results/hieps/wos-smoke
python -m htc.methods.hieps data/processed/interpress --split pilot_100 --out results/hieps/interpress-pilot
```

The default is Qwen2.5-14B-Instruct at the pilot revision on BF16 CUDA. It requires substantial VRAM. The 40 GB A100 handled WOS. Large contexts can require more memory. Reduce --context to split large generic menus. The maximum input plus generation budget defaults to 32,768 tokens capped by the model. Generation reserves 1,000 tokens, samples at temperature 0.5 and uses a deterministic per-document, strategy and call seed. Like the pilot, chat input uses separate user messages for the task and text. Custom --model requires --revision and a compatible chat template. CPU uses float32.

## Strategy semantics

| Keys | Candidate information |
| --- | --- |
| path_single, path_all | Full root-to-target paths |
| bfs_single | Breadth-first hierarchy |
| dfs_single | Depth-first hierarchy |
| flatten_single, flatten_all | Target categories without ancestry |
| parent_single, parent_all | Root choices followed by descendants of selected prefixes |

WOS preserves [HiEPS](https://github.com/MingxuanXia/HiEPS/tree/41bf4bd4b39f23a8b28fb56323c1b68bf8926c06) prompts, the separate DFS domain order, substring matching, set ordering, and parent follow-ups. NumPy is used for reference tie breaking. Oversized WOS inputs fail explicitly to preserve prompt equivalence.

Other datasets use a project adaptation with Turkish or English instructions and stable P path or N node codes. Use label IDs internally even when names repeat. DBpedia, Amazon and Interpress use leaf targets. Flattened DAG nodes contribute all legal ancestries, deduplicated by level. DergiPark, RCV1 and toy allow internal targets and explicit stops in parent traversal. Other mixed-depth sources can set HiEPS(..., mixed=True). If an options menu exceeds context, split recursively, combine multi-answer results or compare single-answer finalists. This changes call counts and is not identical to full-context inference. Text is never silently clipped. An overlong document, singleton or pair of finalists can still exceed budget.

Majority is the raw per-level mode and may be invalid. Path-valid voting maximizes the product of level frequencies raised to their one-based depths over supported legal paths. Generic short paths cast path-specific stop votes at remaining depths. WOS keeps reference missing-child handling and abstains on missing parent. predicted_paths contains the chosen legal path or is empty. The ensemble returns at most one path, even for multi-path input.

## Logs and resume

Use one writer per output directory. Re-run the same command after interruption. run.json pins the model, protocol, package versions, split and taxonomy. Under each hashed document ID the runner checks prompt and text hashes before reusing atomic per-call JSON files containing seed, raw response, token counts, generation seconds and limit flag. Each prediction.json records parsed outputs, votes and total costs including reused calls. predictions.jsonl is rebuilt in split order on completion. Keep these files private under results/. Use a new output folder when changing inputs or code.

## Verification

For replay alone, install only the replay extra with `python -m pip install -e ".[replay]"`. The local replay was verified with Python 3.12 and NumPy 2.4.6.

```bash
python -m htc.methods.hieps.replay
HIEPS_PROCESSED=data/processed WOS_ARCHIVE=results/wos100_qwen14b_results.zip python -m unittest discover -s tests -p test_hieps.py
```

Replay reads the pilot ZIP directly and feeds raw responses through the same strategy code used for live generation. The input fingerprint is SHA-256 over concatenated Python json.dumps([prompt,text]) strings in document, strategy and call order, independently generated from the original WOS100_Colab notebook. The verifier checks the exact prompts and texts, 998 calls, 800 processed strategy outputs and label lists, and 200 votes. On 100 documents majority had 120 correct labels, 44 exact paths and 89 valid paths. Path-valid voting had 125 correct labels, 49 exact and 100 valid paths. This is a replay of archived predictions, not new inference.

The release tests exercise the first ten smoke documents of each other processed dataset with deterministic responses. These checks cover interface compatibility only. RCV1 and TRT Haber require the missing source inputs before release validation. No accuracy claim is made for the generic templates.

## Google Colab

Run `python notebooks/build_colab.py wos --split smoke_10` from the repository root after conversion. The default is WOS smoke_10. Use another processed dataset name and either smoke_10 or pilot_100 for other runs. Upload the generated private results/HiEPS_wos_smoke_10.ipynb to Colab. Alternatively open notebooks/HiEPS.ipynb and upload the generated input ZIP from results/ at step 2. Only use trusted input packages because the runner executes the bundled Python source.

The private notebook contains the selected documents and the current code. Keep both generated files out of Git. Use an A100 runtime with BF16, run the GPU check first, then the remaining cells in order. Authorize Drive at step 3. Step 4 runs the live model and resumes interrupted runs from the same package. Step 5 checks the output count, scores single-path data and writes a results ZIP alongside the checkpoint directory under MyDrive/HiEPS/shared-v1. The local input ZIP is distinct from this results ZIP. Use a fresh runtime for a new smoke test. The GPU check expects at least 35 GiB free.

When the local WOS pilot archive is present, only reference response hashes are bundled for post-generation comparison. No historical responses are served as model output. Sampling and software differences can change exact text and the number of parent follow-up calls. Compare the same documents for compatibility only. These are development examples, not an independent evaluation.

## One upload for six smoke tests

From the repository root run `python notebooks/build_batch.py`. Upload only the private results/HiEPS_six_smoke_10.ipynb to Colab. It embeds the runner and six smoke splits. Keep it out of Git. Run all on an A100 and authorize Drive. The first model load is deferred until generation is needed and the same instance serves all remaining splits. The batch uses an 8192-token context including up to 1000 generated tokens. Large menus can require many more calls than outputs, especially DergiPark. The paired abstracts are the same ten articles in two languages.

The runner checks shared-v1/wos-smoke_10-781489105bf9 in MyDrive/HiEPS against the original WOS reference hashes when bundled. Missing or incompatible WOS data triggers fresh generation. Each run keeps separate dataset directories in smoke-six-<package hash>. The aggregate batch.json includes costs for reused calls too. A failure in one split is recorded and the next split is attempted. The sibling ZIP carries a -partial suffix if any split failed. On interruption rerun the same notebook with the same library versions to reuse saved calls. A completed run contains 60 inputs and 480 strategy outputs. The local packaging check used archived WOS responses and simulated responses elsewhere. It verified one model initialization, complete ZIP export, and zero additional calls on a second pass.
