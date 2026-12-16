# Using the Qwen-Drive language model to improve graph generation

Record of the options discussed on 2026-12-15, and their status. Context: perception is the
bottleneck. With the 10-epoch Stage 1 checkpoint (`stage1_ft_long`), detection AP at 2 m is
about 0.15 and about 60% of near-ego risky pairs never reach the graph. With ground-truth
detections, Stage 3 ego-pair AP is 0.33; with perception it is 0.08.

## What the language model already does in perception

`external/Qwen-Drive-1.0/src/qwen_drive_perception/modeling_perception.py` `infer()` runs the
full vision-language model on every frame (the images plus a text prompt naming the
cameras). The BEV head reads two inputs:

- the language model's final hidden states at the image tokens (the main input);
- the vision encoder's patch features, taken before the merge step.

So every frame already pays for the 4B language model, but only as a frozen feature
extractor. No text is generated and nothing language-specific is used. The graph keeps only
the detector's 256-d query vectors, so the language model's features never reach the GNN
directly.

## Options

### 1. Language-model features on each graph node — IN PROGRESS

- **Idea:** project each detected box into the camera image, average the language model's
  features at the image tokens under it, and add the result to the node's input. This can
  carry visual cues that position and speed cannot: rider posture, a door opening, a
  pedestrian facing the road.
- **Cost:** no extra model pass, because the hidden states are already computed. Only the
  pooling and a larger node input are added.
- **Implementation:**
  - `perception/llm_node_features.py`: pooling, plus a fixed seeded random projection from
    the language model's width to `llm_node_feat_dim` (128). The projection is not
    learned, which keeps the cache small.
  - `FrameQueries.llm_feats`: the pooled features, stored in the perception cache.
  - `FrameAgents.llm_feat`: zeros for the ego, which has no box in its own image.
  - Node cards include the features when `features.use_llm_features` is true
    (`configs/graph/features_ego_llm.yaml`).
- **Test:**
  - Rebuild the perception graphs as `stage1_ft_long_egollm`: same settings as
    `stage1_ft_long_ego`, plus these features.
  - Train Stage 3 with the physics prior on all pairs on both graph versions.
  - Compare ego and near-ego pair AP, in-graph and end-to-end.
  - Ground-truth-detection graphs cannot be used: they never run the vision-language model.

### 2. Ask the language model which road users matter (edge proposer) — NOT STARTED

- **Idea:** prompt per frame with "Which road users could the rider come within 1 m of in
  the next 5 s? Give direction and distance." Map the answers onto detected nodes and
  always connect them to the ego.
- **Pros:** it uses the language side itself.
- **Cons:**
  - generating text costs seconds per frame on the 4B model;
  - it can hallucinate;
  - it has never been prompted for 360° images.
- **Cheap test first:** run it on about 200 test frames and measure the share of truly
  risky ego pairs it names, against the current rule (52% of risky ego pairs reach the
  graph with `builder_ego.yaml`). Build it into Stage 2 only if it clearly wins.

### 3. Scene notes from the language model for the scene and ego heads — NOT STARTED

- **Idea:** generate a short description once per window ("rider filtering between queued
  cars", "pedestrian about to cross"), embed the text and give it to the GNN as a
  scene-level feature.
- **Why:** it targets the generalisation problem directly. The GNN gets a summary of the
  situation that isn't tied to the scenario types seen in training.
- **Cons:** the slowest option and the hardest to validate; there are no text labels for
  risk.

## Limits common to all options

- The language model is frozen, and there are no risk text labels. Options 2 and 3 depend
  on what it already knows about driving.
- None of these brings back agents the detector misses: a missed agent has no node.
- Only the camera is used for other road users. IMU and rider signals exist only for the
  ego.

## Related open checks

- Stage 3 on the perception graphs with and without the detector's query vectors
  (`ablation.with_query_vectors: false`). If AP doesn't change, those features add nothing
  beyond box positions.
- A standard BEV detector baseline on the same data, to judge whether the 4B model is worth
  its cost for perception.

## Option 1: how to finish the test

Graphs `stage1_ft_long_egollm` are being rebuilt (scene `eu_city_Town01_urban_cruise_normal_006050`
done on 2026-12-15; the other 49 in progress). When all 50 exist under
`data/nucarla_test1/graphs/equirect/stage1_ft_long_egollm/future_closeness/`:

The run without language-model features (`stage3_nucarla_test1_long_ego_prior`, on
`stage1_ft_long_ego`) is trained by the main session, which also adds its benchmark entry.
Here, train only the language-model run:

```bash
python scripts/train_risk.py --config training/stage3_nucarla_test1_long_egollm_prior.yaml --heads model/heads_prior_all.yaml
```

Then add only its entry to `configs/eval/benchmark_nucarla_test1.yaml`:

- `{format: equirect, condition: matched_budget, model_ver: stage1_ft_long_egollm, run_name: stage3_nucarla_test1_long_egollm_prior}`

Run `python scripts/evaluate.py --benchmark eval/benchmark_nucarla_test1.yaml`, and compare
the `ego`, `ego_near_10m` and `near_10m` rows of `ego_pairs` (in-graph `ap` and end-to-end
`e2e_ap`). The two graph versions differ only by the language-model features.

Things noticed when checking the first scene:

- The features have a standard deviation of about 1.9 per dimension; other node inputs are
  about 0–1. If training is unstable, scale them down in `fixed_projection`.
- Several nodes share a token cell and so get the same features. The language-model token
  grid is coarse, a few degrees per cell on the equirect view, and duplicate detections
  fall in the same cell.

## Option 1: first result (2026-12-15, validation only)

These are validation numbers only. The benchmark could not be run: the data re-import with
the 2.1 labels had started, and mixing the two label versions would give wrong numbers.

| Validation pair AP | ego_prior (no language-model features) | egollm_prior (with them) |
|---|---|---|
| All pairs, at the best epoch | 0.525 (epoch 1) | 0.552 (epoch 16) |
| Scene, max over epochs | 0.401 | 0.420 |
| Ego pairs, max over epochs | 0.095 | 0.082 |
| Ego pairs within 10 m, max | 0.118 | 0.135 |
| Pairs within 10 m, max | 0.640 | 0.636 |
| Ego pairs, mean of the last 5 epochs | 0.046 | 0.072 |
| Ego pairs within 10 m, mean of the last 5 epochs | 0.073 | 0.113 |

- **No clear gain:** the maxima are within noise. The validation split has only 8 scenes,
  with different scenario types from train.
- **More stable late on:** with the features, the ego metrics hold up better in later
  epochs. Without them, the run peaks at epoch 1 and then degrades.
- **Repeat after the re-import:** rebuild both graph versions on the 2.1 data, then compare
  them on the test benchmark before deciding.
- **wandb runs:** egollm `tck81ne9`; ego_prior trained by the main session.
