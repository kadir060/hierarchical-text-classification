# Shared HiEPS smoke tests

## WOS • Qwen2.5-14B-Instruct BF16 on A100

The [reported Colab summary](wos_colab.json) comes from shared-v1/wos-smoke_10-781489105bf9. The smoke split reuses the first ten pilot documents to test compatibility. It is not held-out evaluation. The input notebook contains reference hashes only. Generation used all eight strategies.

| Measure | Original pilot, first 10 | Shared Colab run |
| --- | ---: | ---: |
| Documents / outputs / calls | 10 / 80 / 100 | 10 / 80 / 100 |
| Input / generated tokens | 92,936 / 9,925 | 92,936 / 9,925 |
| Calls reaching the generation cap | 5 | 5 |
| Generation seconds | 536.381 | 518.515 |
| Majority Micro-F1 / exact | 0.55 / 4 | 0.55 / 4 |
| Path-valid Micro-F1 / exact | 0.60 / 5 | 0.60 / 5 |
| Valid paths under path-valid voting | 10 | 10 |

The notebook reported 100 matching response hashes out of 100 reference calls. The original counts and timing were recounted locally from the pilot ZIP. The shared column is transcribed from the Colab output. The timing difference of 17.87 seconds in one run is insufficient to infer a speedup.

To independently verify and import the actual results archive from the repository root, use the replay dependencies and original pilot ZIP described in [the runner guide](../../docs/hieps.md).

```bash
python -m experiments.smoke.import_wos ~/Downloads/wos-smoke_10-781489105bf9.zip
```

The importer checks the run identity, reported summary, document order, prompts, texts, seeds, raw responses, token counts, limits, timing totals and regenerated predictions. It keeps the verified archive under ignored results/. The file HiEPS_wos_smoke_10.zip is an input bundle and cannot replace the results archive.

## DBpedia • prepared

Run `python notebooks/build_colab.py dbpedia --split smoke_10` and upload results/HiEPS_dbpedia_smoke_10.ipynb to Colab. The current package fingerprint starts with b330772638a0. Check for 10 ordered articles starting at dbpedia:eval5k:912 and 298 nodes (9 / 70 / 219). This uses the shared English ID-based templates. There is no DBpedia reference hash set.

Expect 80 strategy outputs. Call count depends on parent traversal and context limits. Inspect valid paths, exact match, Micro-F1 and limit hits before scaling up. A tiny local CPU model exercised generation and ZIP export for all ten documents. This checks the pipeline only. Qwen14B scores are pending.

See the [six-split audit](six/README.md) for the subsequently verified WOS records and other datasets.
