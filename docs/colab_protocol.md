# Six-dataset HiEPS experiment runbook

Use the same private notebook throughout a run. Each contains code, labels and source text. Keep notebooks, Drive checkpoints and raw archives outside Git. Build from the repository root with Python 3.11+ and the six local processed releases. Rebuilding after code changes can change the experiment tag. Preserve the original input notebook alongside each ZIP.

| Stage | Private file in results/ | Inputs | Logical strategy outputs | Decision |
|---|---|---:|---:|---|
| Paired smoke | HiEPS_V4_Hybrid_smoke_10.ipynb | 60 | 960 | Review both arms |
| Development | HiEPS_pilot_100.ipynb | 600 | 4800 | Select policies |
| Independent evaluation | HiEPS_holdout_100.ipynb | 600 | 4800 | Report frozen choices |

The original smoke notebook tag is 8aff624bf8ac. The first ten pilot items per dataset are the smoke examples. Treat the pilot as development, including the WOS100 examples used earlier. There are 500 source IDs per 600 inputs because the two DergiPark languages share articles. No extra datasets or HGCLR components are needed.

## Rebuild and simulate

```sh
python notebooks/cohorts.py
python notebooks/build_compare.py --split smoke_10
python notebooks/build_compare.py --split pilot_100
python notebooks/build_compare.py --split holdout_100
python notebooks/check_protocol.py audit
```

The frozen [manifest](../experiments/prompt/cohorts.json) records IDs in order. The builder refuses changes to this manifest. It preserves the existing WOS holdout. Other holdouts use a seed-43 permutation of the released test partition and the first 100 eligible IDs. Reject pilot IDs and text collisions after Unicode case folding and whitespace normalization, including collisions within the selected holdout. Check both languages jointly for DergiPark. This is within-corpus exact deduplication. It does not detect paraphrases or remove all train/test similarities. Keep paired IDs together for any resampling. The older WOS holdout notebook uses the same evaluation IDs, so avoid inspecting its scores before freezing decisions.

The offline check executes trusted local notebook packaging cells and simulates an all-NONE generator. It checks input loading, complete runs, restart without generation, archive validation and pilot sweeps. It cannot measure model quality, tokenizer-dependent partitioning, Drive behavior or GPU cost.

## Colab sequence

1. Start with the paired smoke notebook. Use a CUDA GPU with BF16 support and at least 35 GiB free. Run all and authorize Drive. Check the actual GPU and compute-unit rate. Save the completed compare ZIP and the input notebook. If interrupted, rerun the same file with the same GPU type and package versions. A partial ZIP is diagnostic only.
2. Audit the ZIP locally. Review per-dataset path-valid Micro-F1 and exact counts alongside generation time, malformed outputs, abstentions and validity. Check DergiPark separately. If both arms still fail to surface relevant paths, diagnose routing before scaling. Historical WOS used name prompts. Timings across hardware and prompts are descriptive.
3. Record the chosen prompt, rationale, GPU, measured CU/hour and elapsed time before running the pilot. Choose V4 or Hybrid in the first cell. Only that arm runs. The pilot recomputes the ten smoke documents in a separate namespace. Estimate generation hours as ten times the chosen arm's summed smoke seconds divided by 3600. Add runtime overhead and measure actual billed units separately.
4. Audit the pilot with --sweep. Freeze the arm and any selected policy in the research log before opening holdout results. Run the holdout with the same arm. The independent notebook now fixes V4 for 100 documents per dataset. Run the GPU cell separately before continuing. See the research log for both frozen masks. Do not tune on holdout. Keep original method comparisons and any empirically chosen variants separate.

## Verify and analyze

```sh
python -m experiments.prompt.audit results/compare-8aff624bf8ac.zip
python -m experiments.prompt.audit results/compare-efeab424db79-pilot_100-V4.zip --sweep
python -m experiments.prompt.audit results/compare-262ca8712281-holdout_100-V4.zip
```

Use actual ZIP names and the chosen arm. Pass --book for an archived notebook and --out for a fresh report directory. The default destination is results/ plus the archive stem. The audit checks the package fingerprint against run metadata, raw response references, seeds, format flags, resource totals, stored strategy votes, metrics and summary tables. It does not regenerate tokens or independently parse every menu into paths.

- summary.csv contains both voting rules. unique_cost.csv counts shared generations once. Neither measures end-to-end billing.
- documents.csv stores hashed IDs, exact matches and costs. strategies.csv reports individual path sets and costs. paired.csv gives smoke wins, ties, historical context and Hybrid minus V4 differences.
- Pilot --sweep evaluates 255 nonempty strategy masks per dataset by path-valid voting in canonical STRATEGIES order, bit zero first. No search is allowed on holdout.
- adaptive.csv reports A2, A3 and Progressive on the original order. Pilot --sweep also tries all other permutations of the five singles for Progressive. An exit needs a unique path per contributing strategy. Ambiguous DAG predictions and abstentions count toward the denominator without a vote. A2 and A3 require unanimity, Progressive requires a strict majority after two through five strategies. Otherwise use full PVV. Exit 8 denotes fallback. Costs are offline simulations with reused calls, not measured deployment latency. AP-6 and AP-7 remain deferred. Any different policy chosen later must be explicitly frozen and added to evaluation before inspecting the holdout.

### Optional prespecified pilot selections

Before the holdout run, commit a JSON plan with the chosen arm, one mask and one complete order common to all corpora. Pass its path via --frozen when auditing the holdout ZIP. The audit checks the arm, mask range and permutation, then writes frozen.json, frozen_subset.csv and frozen_progressive.csv alongside the original controls. Freezing before inspecting data is a research procedure. The software cannot certify when a plan was chosen. The following illustrates the schema using the full ensemble and original order.

```json
{"arm":"V4","mask":255,"order":["path_single","dfs_single","flatten_single","bfs_single","parent_single"]}
```

## HiEPS-SS selection and frozen evaluation

Use the existing V4 pilot and holdout notebooks. Collect every strategy once for all offline comparisons. No additional Colab execution is required for strategy selection. The WOS30 diagnostic uses a different name-based protocol and has no role in fitting these masks.

```sh
python -m experiments.prompt.audit results/compare-efeab424db79-pilot_100-V4.zip --sweep --out results/pilot_v4
python -m experiments.prompt.audit results/compare-262ca8712281-holdout_100-V4.zip --ss-plan results/pilot_v4/ss_plan.json --out results/holdout_v4
```

Use the actual archive names. The pilot audit automatically produces ss_summary.csv, ss_ranking.csv, ss_steps.csv and ss_plan.json. Save the plan with the experiment record before viewing the holdout. The second command checks the model, prompt arm, cohort fingerprint and mask membership. It scores only the initial and frozen SS masks for that baseline and records ss_applied.json. Add --frozen separately for an optional prespecified adaptive order and global subset. Never pass --sweep on holdout.

The primary common comparison starts with all eight strategies per dataset. Amazon additionally starts with six, excluding both flattened strategies (mask 207), following the strategy inventory in Tables 3 and 8. Our code-based multi prompts differ from the authors' Amazon implementation. Keep the six- and eight-strategy denominators separate. Each dataset and language gets its own fixed selection. Cost savings are retrospective generation seconds, not a refund of the full pilot/holdout GPU charges. See [selection rules and WOS replay](../experiments/wos100/selection/README.md).

For deployment, wrap an existing HiEPS classifier in `htc.methods.hieps_ss.HiEPSSS(model, mask)` and call its predict method with the usual item and backend. Removed strategies make no backend calls. No model weights or prompt templates are changed.
