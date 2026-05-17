# Concepts → where they show up in this repo

Each concept is followed by a concrete pointer: a file:line, command, output we
observed, or config key. The goal is that every idea has at least one place you
can `grep` to and poke at.

---

## 1. Problem framing

### MDP / POMDP
Robot picks an action from an observation, world transitions, repeat. PushT is a
POMDP because we see pixels (`(96,96,3)`) instead of the underlying physics
state (block pose, contacts).

**In our code:** `pusht/main.py:69-96` is a literal POMDP loop —
`obs → policy(obs) → action → env.step(action) → next obs`.

### Observation vs. state
The env exposes both: `pixels` (image) and `agent_pos` (pusher xy). The T-block
pose is hidden, which is why the policy needs vision.

**Pointer:** `pusht/main.py:71-83` — we read both keys from `obs` and feed them to the
policy as `observation.image` and `observation.state`.

---

## 2. How the policy is learned

### Imitation learning (vs. RL, vs. model-based)
We trained on `(observation, action)` pairs from human teleop, no reward signal
involved. `lerobot/pusht` on the Hub is ~200 such episodes.

**Pointer:** the training command in `README.md` —
`lerobot-train --dataset.repo_id=lerobot/pusht --policy.type=diffusion`.
The `dataset.repo_id` *is* the demonstration pile.

### Behavior cloning
The simplest IL: regress `π(o) → a*` directly. That's what
`policy.type=diffusion` is doing under the hood, just with a generative head
instead of an L2 regressor.

**Pointer:** `pusht/main.py:87` — `policy.select_action(batch)` is the single forward
pass that constitutes our learned mapping.

### Covariate shift (the BC failure mode)
Tiny prediction errors steer you off the demo distribution into states no
expert ever showed. Symptom in our run: episodes 0 and 1 ran the full 300 steps
without converging — the policy was probably visiting state regions where the
demo coverage was thin.

**Pointer:** the rollout output —
```
ep 0: steps=300 reward=41.44 success=False
ep 1: steps=300 reward=39.64 success=False
ep 2: steps=122 reward=44.13 success=True
```

---

## 3. The three failure modes BC has, and how Diffusion Policy fixes them

### (a) Multimodality
Different humans push the same block from different sides. A regressor averages
those into nonsense. Diffusion sidesteps this: different noise seeds yield
different valid trajectories.

**Pointer:** the diffusion sampling loop is inside
`.venv/lib/python3.12/site-packages/lerobot/policies/diffusion/modeling_diffusion.py`
(search for `conditional_sample` / `scheduler.step`). We don't call it
directly — `policy.select_action` calls it internally on the first step of each
chunk.

### (b) Compounding error → action chunking
Predict `horizon=16` future actions in one shot, execute `n_action_steps=8`
open-loop, replan. Smoother trajectories, fewer decision points to make
mistakes at.

**Pointer (config values we read):**
```
$ python -c "from lerobot.configs.policies import PreTrainedConfig; \
   import lerobot.policies.diffusion.configuration_diffusion; \
   cfg = PreTrainedConfig.from_pretrained('lerobot/diffusion_pusht'); \
   print(cfg.n_obs_steps, cfg.horizon, cfg.n_action_steps)"
2 16 8
```
The `8` is why we don't have to worry about feeding history ourselves — the
policy buffers actions internally.

### (c) Temporal context → observation history
The model needs the last `n_obs_steps=2` frames to disambiguate motion. The
policy stacks them internally; we just call `select_action` once per env step.

**Pointer:** `pusht/main.py:92` (`policy.reset()` between episodes) — that clears
both the action queue and the obs history.

---

## 4. Diffusion Policy specifically

### Forward / reverse diffusion
Training adds Gaussian noise to expert action chunks; inference starts from
pure noise and denoises step by step, conditioned on the current observation.

**Pointer:** the noise scheduler config —
```
.venv/lib/python3.12/site-packages/lerobot/policies/diffusion/configuration_diffusion.py
```
Look for `noise_scheduler_type` (DDPM/DDIM) and `num_train_timesteps`.

### Denoiser network (U-Net vs. transformer)
`lerobot/diffusion_pusht` uses a 1-D conditional U-Net over action sequences.
Image features come from a small ResNet, state from an MLP, both injected as
conditioning.

**Pointer:** in the same `modeling_diffusion.py`, classes
`DiffusionConditionalUnet1d` and `DiffusionRgbEncoder`.

---

## 5. Where the policy actually lives in the math

Conceptually:
```
π_θ(a₀:H | o_{-k:0})
```
Action chunk conditioned on observation history. Other LeRobot policies
substitute different generative heads:

| Policy | Generative mechanism | Where to find it |
|---|---|---|
| `diffusion` | iterative denoising | `lerobot/policies/diffusion/` |
| `act` | CVAE + transformer | `lerobot/policies/act/` |
| `vqbet` | VQ tokens + autoregressive | `lerobot/policies/vqbet/` |
| `tdmpc` | model-based planning | `lerobot/policies/tdmpc/` |
| `smolvla`, `pi0`, `pi05` | VLA fine-tunes | `lerobot/policies/{smolvla,pi0,pi05}/` |

**Pointer:** `ls .venv/lib/python3.12/site-packages/lerobot/policies` to see the
full menu.

---

## 6. The systems-level concepts you actually trip over

### Normalization / denormalization
Networks expect inputs near zero, unit-ish variance. PushT pixels live in
`[0,255]` and pusher coords in `[0,512]`; both have to be rescaled before the
model, and actions have to be unrescaled after. Stats are computed once over
the training set and **must travel with the checkpoint**.

**Pointer:** `pusht/main.py:71-79, 89-90` — the four manual transforms:
```python
img   = (pixels/255 - imagenet_mean) / imagenet_std
state = 2 * (agent_pos - state_min) / (state_max - state_min) - 1
action_env = (action_norm + 1)/2 * (action_max - action_min) + action_min
```

### What happens when normalization gets lost
The first version of `pusht/main.py` skipped this. Symptom: pusher barely moved, T
never finished, reward ~0. The smoking gun was this warning during model load:
```
WARNING:root:Unexpected key(s) when loading model:
['normalize_inputs.buffer_observation_image.mean', ...,
 'unnormalize_outputs.buffer_action.min']
```
Old checkpoint stored stats inside `model.safetensors`; lerobot 0.5+ moved them
to external JSONs that this checkpoint doesn't ship → they got silently
dropped on load.

**Pointer:** `pusht/main.py:37-59` (`load_legacy_norm_stats`) is the workaround —
read the buffers directly from the safetensors and apply them by hand.

### Receding-horizon / chunked execution
Predict H actions, execute n < H, replan with newest observation. We get this
for free from `select_action` (it pops from the internal queue).

**Pointer:** the `cfg.horizon=16, cfg.n_action_steps=8` we printed above.

### Action representation
PushT's action is a **target pixel position** the pusher should move toward
next frame; the sim runs PD control to that target. Not torques, not
velocities.

**Pointer:** `env.action_space` from our smoke test — `Box(0.0, 512.0, (2,),
float32)`.

### Frequency
Demos and rollout are at 10 Hz. Mismatched frequency between training data and
deployment is a silent killer.

**Pointer:** `PushtEnv.fps = 10` in
`.venv/lib/python3.12/site-packages/lerobot/envs/configs.py:135`. We render
videos at the same rate via `imageio.mimsave(out, ..., fps=10)` —
`pusht/main.py` (search `fps=10`).

### Episode lifecycle
```python
policy.reset()           # clear action queue + obs history
obs, _ = env.reset(...)  # randomize start
while not done:
    a = policy.select_action(normalize(obs))
    obs, r, terminated, truncated, _ = env.step(unnormalize(a))
```
Termination = success (T mostly on goal). Truncation = ran out of steps
(`max_episode_steps=300`).

**Pointer:** `pusht/main.py:62-98`.

### The training-data path (we skipped it, but it's where everything starts)
```
human teleop → recorded (image, state, action) tuples → HF Hub dataset
            → lerobot-train consumes it → checkpoint
```

**Pointer:** `lerobot-record` and `lerobot-teleoperate` in
`.venv/bin/`. Visualize the existing pile with
`uv run lerobot-dataset-viz --repo-id lerobot/pusht --episode-index 0`.

---

## 7. The frontier (names worth knowing)

### VLAs (Vision-Language-Action models)
Big multimodal backbones that take `(image, language) → actions`. Fine-tune on
small task data, generalize broadly. LeRobot ships several.

**Pointer:** `ls .venv/lib/python3.12/site-packages/lerobot/policies` — the
`pi0`, `pi05`, `smolvla`, `groot`, `wall_x`, `xvla`, `pi_gemma.py`,
`multi_task_dit` directories are all VLA family.

### Cross-embodiment / Open X-Embodiment
Train on data aggregated from many robots, transfer to a new one. This is what
makes VLAs generalize.

**Pointer:** browse Hub datasets under `lerobot/` —
`https://huggingface.co/lerobot` — most are single-embodiment, but VLA training
sets pull from many.

### Sim-to-real gap
Sim-trained policies often fail on hardware. PushT is sim-only, so we don't
hit it. The moment you swap `gym_pusht` for an SO-100 driver, you do.

**Pointer:** `lerobot/robots/` (real robot drivers) vs `lerobot/envs/` (sim
configs) — two different sets of "envs" the same `select_action` loop can
plug into.

---

## A useful mental anchor

What we ran is the smallest vertical slice of modern robot learning:

```
demos → behavior cloning with a generative (diffusion) head
      over short action chunks → eval in sim
```

Every other algorithm in this space is a perturbation:
- swap diffusion → ACT/VQ-BeT/transformer
- swap "demos" → "demos + RL"
- swap sim → hardware
- scale the dataset by 1000× and you have a VLA

---

## Recommended reads

- **Diffusion Policy** (Chi et al., 2023) — the paper our checkpoint
  implements.
- **ACT / Aloha** (Zhao et al., 2023) — bimanual benchmark + the chunking
  transformer.
- **Open X-Embodiment** (2023) — the cross-robot data collective.
- **OpenVLA / Pi0** (2024) — the VLA frontier.
