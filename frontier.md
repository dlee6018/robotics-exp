# Frontier roadmap

What to do after PushT, given a Blackwell GPU. Opinionated. The recommended
project is at the top; the broader landscape (Isaac Lab, Cosmos, π models)
follows.

---

## What Blackwell unlocks

Things that were hours on MPS become minutes:

- **PushT Diffusion Policy from scratch** (200k steps): ~30 min vs. ~12h on MPS.
- **Aloha ACT from scratch**: under an hour.
- **Massively parallel sim**: thousands of envs in lockstep on one GPU.
- **VLA fine-tuning**: 2–8B parameter models with BF16/FP8 — Blackwell's native
  FP8 is a real speedup here.

**Setup gotcha.** Blackwell is `sm_120`. You need CUDA ≥ 12.8 and PyTorch ≥ 2.7
(or nightly). Older wheels silently fall back to slow paths or crash. Verify:

```bash
python -c "import torch; print(torch.cuda.get_device_capability())"
# expect (12, 0) on Blackwell
```

---

## The recommended project: LIBERO + VLA fine-tune

> Fine-tune SmolVLA (then π0.5) on the LIBERO benchmark, beat the published
> numbers on at least one suite, then probe language generalization on
> held-out tasks.

That's a real research-shaped project. Single GPU. One to two weeks of
focused evening/weekend work. Touches every frontier workflow you'd want.

### Why LIBERO

LIBERO is the standard benchmark of **130 language-conditioned manipulation
tasks** in MuJoCo, organized into 4 suites — Spatial, Object, Goal, Long.
Every serious VLA paper of the last 18 months reports LIBERO numbers
(OpenVLA, π0, π0.5, SmolVLA, GR00T, Octo, RDT). It's the largest jump in
concept coverage you can buy with one project:

| Concept | PushT | LIBERO |
|---|---|---|
| 3D manipulation with a real arm (Franka) | ✗ | ✓ |
| Multi-camera (wrist + front) | ✗ | ✓ |
| Language conditioning ("place the soup in the basket") | ✗ | ✓ |
| Multi-task training | ✗ | ✓ |
| Long-horizon (10+ subgoals) | ✗ | ✓ |
| Standard benchmark with published baselines | ✗ | ✓ |
| Native LeRobot support | ✓ | ✓ (`--env.type=libero`) |
| Tractable on a single Blackwell | ✓ | ✓ |

LeRobot ships LIBERO as a first-class env (see `libero` in
`lerobot/envs/configs.py:262`). Datasets are on the Hub at
`lerobot/libero_spatial`, `lerobot/libero_object`, `lerobot/libero_goal`,
`lerobot/libero_10`, ~500 demos each with language annotations.

### Phase-by-phase plan

Each phase has a deliverable so you know if it worked.

#### Phase 1 — feel the data (1 evening)

Download and visualize. You'll see paired wrist + front camera streams,
joint state, gripper state, and a language instruction per episode. The
moment "VLA inputs" stop being abstract.

```bash
uv add "lerobot[libero]"
uv run lerobot-dataset-viz --repo-id lerobot/libero_spatial --episode-index 0
```

**Deliverable:** you can name every key in an observation and what
it represents.

#### Phase 2 — non-VLA baseline (1 evening)

Train ACT or Diffusion Policy on LIBERO-Spatial. Gives you a number to
beat and forces you to handle multi-camera obs and 7-DoF action spaces.
Expect ~50–60% success.

```bash
uv run lerobot-train \
    --dataset.repo_id=lerobot/libero_spatial \
    --policy.type=act \
    --env.type=libero \
    --env.task=libero_spatial \
    --steps=50000 --batch_size=64 \
    --output_dir=outputs/train/libero_act
```

**Deliverable:** ACT success rate on LIBERO-Spatial, eval video.

#### Phase 3 — fine-tune SmolVLA (1 weekend)

The frontier part. SmolVLA is ~2B params, language-conditioned,
pretrained on the LeRobot Community Dataset. Fine-tune on the same data,
watch success rate jump 20+ points. The value of pretraining made
tangible.

```bash
uv run lerobot-train \
    --dataset.repo_id=lerobot/libero_spatial \
    --policy.type=smolvla \
    --policy.pretrained_path=lerobot/smolvla_base \
    --env.type=libero \
    --env.task=libero_spatial \
    --steps=20000 --batch_size=32 \
    --output_dir=outputs/train/libero_smolvla
```

What you'll learn: action tokenization, language embedding pipelines,
BF16/FP8 mixed precision (Blackwell shines), per-task eval reporting.

**Deliverable:** SmolVLA success rate, side-by-side with ACT.

#### Phase 4 — push to π0.5 (stretch)

π0.5 is the current open-weights VLA frontier. Hierarchical inference:
high-level subgoal generation, then low-level action prediction.
Generalizes to unseen environments. Fine-tune on LIBERO-Long (hardest
suite) — you're effectively reproducing recent paper results.

```bash
--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base
```

Larger model (~3–8B), needs gradient checkpointing. Blackwell handles it.

**Deliverable:** π0.5 success rate on LIBERO-Long.

#### Phase 5 — language generalization (the research moment)

Take your fine-tuned model and run it on tasks it *wasn't* trained on,
using only the language instruction. Discover whether the model
composes or memorized. Record failure videos — they're always
interesting.

**Deliverable:** held-out evaluation table + 2-3 failure-mode hypotheses
you can articulate.

### What LIBERO teaches that PushT couldn't

1. **Multi-camera observation pipelines** — `observation.images.wrist`,
   `observation.images.front`. Real VLAs ingest multiple streams.
2. **Language-conditioned policies** — same model, different text,
   different behavior. The defining feature of modern VLAs.
3. **Action chunking on 7-DoF arms** — joint targets in radians,
   gripper open/close. Not pixel coordinates.
4. **Multi-task training** — one model, many tasks. Forces you to
   reason about task embeddings and capacity.
5. **Pretraining → fine-tune workflow** — Phase 3 will dramatically
   outperform Phase 2 on the same data. That's the VLA thesis,
   demonstrated.
6. **BF16/FP8 mixed precision** — required for VLAs to fit and run
   fast. Blackwell's killer feature.

### Realistic alternatives, ranked

| Task | What it teaches that LIBERO doesn't | Why not first |
|---|---|---|
| **Aloha cube transfer** | Bimanual coordination, canonical ACT | Single task, no language, less frontier |
| **Isaac Lab manipulation + RL** | Massively parallel sim, PPO at scale | More about RL than the VLA frontier |
| **RoboCasa kitchen** | Photorealistic, very long horizon | LeRobot integration rougher; more setup pain |
| **GR00T humanoid** | Whole-body control, NVIDIA stack | Higher setup; humanoids are a tangent unless you care |
| **Real SO-101 + teleop** | Closes the *physical* loop | Hardware lead time; better as Phase 5+ |

If you do LIBERO well, none of these are intimidating afterward — they're
variations on the same skeleton.

---

## The broader landscape (where LIBERO sits)

LIBERO is intentionally a single substrate. The full frontier has more
layers; here's where each fits relative to what you'll have built.

### NVIDIA Isaac Lab — the simulation upgrade

GPU-accelerated robot sim built on Isaac Sim / PhysX 5. Killer feature:
thousands of parallel envs stepping in a single CUDA call. PushT runs 1
env on CPU; Isaac Lab runs 4096 on one GPU.

What it unlocks:
- **Real RL** — PPO with 4096 envs converges in minutes.
- **Photorealistic rendering via Omniverse RTX** — sim-to-real becomes
  more realistic.
- **Manipulation + locomotion + humanoid tasks** built in (Franka, UR,
  ANYmal, Spot, Unitree, H1, G1).
- **LeRobot integrates with it** — see the `isaaclab_arena` env type at
  `lerobot/envs/configs.py:391`.

When to do it: after Phase 3 of LIBERO, if you want to graduate from
MuJoCo to a "real" sim and explore RL alongside imitation.

Starter task:
```bash
python scripts/train.py \
    --task Isaac-Lift-Cube-Franka-v0 \
    --num_envs 4096
```

### NVIDIA Cosmos — world foundation models

Cosmos is NVIDIA's family of large generative video models conditioned
on text/images/actions. Three subfamilies, each plays a different role:

| Subfamily | What it does | Where it fits |
|---|---|---|
| **Cosmos-Predict** | image + actions → predicted future video | Learned simulator, model-based RL, dreaming |
| **Cosmos-Transfer** | sim render with depth/seg → photoreal video | The closer to sim-to-real: realify Isaac Lab renders |
| **Cosmos-Reason** | VLM that reasons about physical scenes | Data labeling, plan evaluation |

Where Cosmos fits in your stack:
1. Train policies in Isaac Lab (fast, parallel, synthetic-looking).
2. Use Cosmos-Transfer to randomize/realify rendered observations —
   high-fidelity learned domain randomization.
3. Optionally use Cosmos-Predict as a world model for offline rollouts
   or for evaluating policies without running the sim.

Open weights on HF (`nvidia/Cosmos-Predict2-*`,
`nvidia/Cosmos-Reason1-*`, etc.). 7B/14B variants. Blackwell handles
inference comfortably; full fine-tuning needs multiple GPUs.

When to do it: after Isaac Lab is comfortable. This is research-mode —
no clean "Cosmos + LeRobot" recipe yet, you'd be exploring.

### Pi (Physical Intelligence) models

The strongest open-weights VLAs.

- **π0** (Sept 2024) — pretrained on a giant teleop dataset across many
  robots. Fine-tunes well on small task data.
- **π0.5** (April 2025) — adds explicit hierarchical inference (high-level
  subgoals → low-level actions). Generalizes to *unseen homes*. Current
  open-weights frontier.

LeRobot ships both: `lerobot/policies/pi0/` and `pi05/`. Phase 4 of the
LIBERO project hits π0.5 directly.

### NVIDIA GR00T N1 / N1.5 — the humanoid VLA

NVIDIA's humanoid foundation model. Integrated in LeRobot at
`lerobot/policies/groot/`. If you care about humanoids or want the full
NVIDIA stack to be consistent (Isaac Lab + GR00T + Cosmos), this is the
natural pick. More vertical setup than LIBERO; do it after.

---

## Suggested order, given the GPU

```
1. Train PushT properly on Blackwell             (1 evening)   — what good looks like
2. LIBERO Phase 1 + 2: data, ACT baseline        (1 evening)   — multi-cam, 7-DoF
3. LIBERO Phase 3: SmolVLA fine-tune             (1 weekend)   — feel a VLA
4. LIBERO Phase 4: π0.5 fine-tune                (1 week)      — frontier policy
5. LIBERO Phase 5: language generalization       (open)        — research mode
6. Isaac Lab: Lift-Cube PPO + LeRobot eval       (1 weekend)   — parallel sim
7. Cosmos-Transfer over Isaac Lab renders        (open)        — sim-to-real bridge
8. Optional: GR00T humanoid, real SO-101         (open)        — vertical specialization
```

Steps 1–5 are well-trodden, you'll succeed and learn a lot. Step 6 is a
clean lateral expansion. Steps 7+ are where you cross into research
territory.

---

## What to read alongside

- **LIBERO** (Liu et al., 2023) — the benchmark spec.
- **OpenVLA** (Kim et al., 2024) — the canonical VLA paper, baseline numbers.
- **π0 / π0.5** (Physical Intelligence, 2024–2025) — current frontier.
- **SmolVLA** (HuggingFace) — what you'll fine-tune in Phase 3.
- **Isaac Lab docs + RSL-RL examples** — for parallel-sim RL.
- **Cosmos technical report** (NVIDIA, 2025) — what world foundation
  models actually do.
