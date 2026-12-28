# Submit RoboDojo Real-time results

On the other boards the simulator stands still while the agent thinks. Here the world goes on: the conveyor keeps running and the second arm keeps moving, for as long as the agent needs. A slow agent finds the object gone.

Read [`SUBMIT.md`](../../SUBMIT.md) first, then [RoboDojo's guide](../robodojo/SUBMIT.md). Everything there applies here too, except for what this page says.

**Before you run,** add [`realtime.py`](realtime.py) and RoboDojo's [`recorder.py`](../robodojo/recorder.py). The world while the agent thinks can only be recorded during the run, never afterwards.

## How much to run

**All 250 samples, once each:** the 5 RoboDojo tasks in which something moves by itself × 50 layouts.

| | |
|---|---|
| **Which tasks?** | `match_and_pick_from_conveyor`, `pick_from_conveyor_by_image`, `imitate_sorting_sequence`, `make_kong`, `play_tic_tac_toe` |
| **How often?** | Each layout once. Not the best of several tries, and no average over seeds. |
| **Only a part of it?** | No. `check.py` lists every sample that is missing. |
| **The simulator or your model server crashed?** | Run the sample again, at most twice. After three crashes it is a failure. |
| **A reply was slow, or needed a retry?** | That is no crash. Its time counts, and the sample is not run again. |
| **Already ran these tasks for the RoboDojo board?** | They have to be run again: the world stood still then. Times cannot be added to an old run. |

The two boards are separate. You can submit to one or both, each with its own folder and dataset.

## What you hand in

The same folder as for RoboDojo, with three additions:

| File | What is new here |
|---|---|
| `submission.json` | `"benchmark": "robodojo-realtime"`, and `protocol.hardware` |
| `traces/<sample>.json` | `waits` in every turn: how long the agent took, and how far the world went on meanwhile |
| `states/<sample>.npz` | also every step that passed while the agent was thinking, marked in the array `waiting` |
| `results.jsonl`, `scenes/`, `README.md` | nothing. `steps` leaves out the thinking, see below |

`realtime.py` writes `waiting` and gives you `waits`, so you do not count anything yourself.

## How time passes

1. The agent gets an observation, and the simulator pauses.
2. You measure how long the agent takes, in seconds.
3. The simulator runs on for as long, 25 control steps a second, rounded up. The robot keeps its last command.
4. Then the agent's action is carried out, in the world as it is by then.

So the result does not depend on how fast your simulator is, only on how fast your agent is.

- **What counts as thinking:** everything between an observation and the action it leads to. The model with its network and queue, failed calls and retries, other models such as SAM3, and planning.
- **What does not:** the simulator's own work, that is physics, rendering and recording.
- **Thinking uses up no steps.** RoboDojo's step limits stay as they are and count only what the robot does. `steps` in `results.jsonl` and in `calls` counts the same way.
- **The episode can end while the agent thinks,** as a success or a failure. The reply then comes too late and is not carried out.
- **The robot holds its last command while the agent thinks.** It can still be pushed by what moves. Moving on while thinking is not supported yet.

## Run it

### With RoboDojo's own evaluation

You change one file, your policy's `deploy.py`. RoboDojo itself, its tasks and its scoring stay as they are.

1. Copy `realtime.py` and `recorder.py` into `XPolicyLab/policy/<POLICY>/`.
2. Keep `eval_batch: false` in its `deploy.yml`, so that one simulator runs one episode at a time.
3. Change `eval_one_episode` in its `deploy.py`. The lines marked `+` are new:

```python
import json                                                         # +
from pathlib import Path                                            # +

from .realtime import Realtime                                      # +
from .recorder import Recorder                                      # +

ROBODOJO = Path(__file__).resolve().parents[3]                      # +
OUT = ROBODOJO / "submission"                                       # +


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    sample = f"{TASK_ENV.task_name}-{TASK_ENV.env_seeds[0]:02d}"    # +
    recorder = Recorder(TASK_ENV, ROBODOJO / "Assets")              # +
    world, turns = Realtime(TASK_ENV, recorder), []                 # +

    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            with world.wait():                                      # + the world goes on for as long as this takes
                model_client.call(func_name="update_obs", obs=obs)
                actions = model_client.call(func_name="get_action")
            first = world.steps                                     # +
            for action in actions:
                if world.ended:                                     # + also if it ended while the agent was thinking
                    break
                TASK_ENV.take_action(action)
            calls = [{"name": ..., "args": ..., "steps": [first, world.steps]}]                     # +
            turns.append({"input": ..., "output": ..., "waits": world.waits(),                      # +
                          "calls": calls if world.steps > first else []})                           # + none if the reply came too late
    except Exception:                                               # + RoboDojo's client deals with it
        recorder.abandon()
        raise
    if TASK_ENV.unstable_envs:                                      # + does not count, a spare layout takes its place
        recorder.abandon()
        return
    recorder.save(OUT / f"states/{sample}.npz", OUT / f"scenes/{sample}.usdc")                      # +
    trace = {"sample": sample, "instruction": TASK_ENV.obs_manager.instruction[0], "turns": turns}  # +
    (OUT / "traces").mkdir(exist_ok=True)                                                           # +
    (OUT / f"traces/{sample}.json").write_text(json.dumps(trace))                                   # +
```

4. Run your policy's `eval.sh` as usual, once for each of the five tasks.
5. Write `results.jsonl`: `success` and `score` of each layout are in RoboDojo's `_result.json`, `steps` is `world.steps` at the end of the episode, which is where the trace's last call ends.

- **`input` and `output`** are what the model was given and what it wrote. Let your policy server return the text along with the actions.
- **No `update_obs` between the actions of a chunk,** as many policies have it. If yours needs those images, send them with the next turn's, inside `world.wait()`. A wait of its own for each would cost at least one step every time.

### With your own loop

```python
from realtime import Realtime
from recorder import Recorder

env.reset(seed=[layout_id])                      # RoboDojo's evaluation environment
recorder = Recorder(env, "RoboDojo/Assets")      # before the first action
world = Realtime(env, recorder)                  # records every action from here on: do not call recorder.step()

while not world.ended:
    observation = env.get_obs()
    with world.wait():                           # around every call of the model
        reply = agent(observation)
    first, calls = world.steps, []
    if not world.ended:                          # else the reply came too late
        carry_out(reply)                         # env.take_action(...) as often as it needs
        calls = [{"name": "move", "args": ..., "steps": [first, world.steps]}]
    turns.append({"input": ..., "output": reply, "waits": world.waits(), "calls": calls})

recorder.save(f"states/{sample}.npz", f"scenes/{sample}.usdc")
```

- **Tools that take time** get their own `with world.wait("sam3"):` where they are called, also in the middle of the agent's code.
- **Run one environment per simulator** (`num_envs: 1`).
- **Give the agent its hardware for itself.** If several rollouts ask one model at the same time, they slow each other down, and that time counts. To save GPUs, let them take turns: wait until the model is free first, then enter `world.wait()`.

## submission.json

Besides [RoboDojo's fields](../robodojo/SUBMIT.md#submissionjson):

| Field | |
|---|---|
| `benchmark` | `"robodojo-realtime"` |
| `protocol.hardware` | what one copy of the agent ran on, and how many rollouts shared it, e.g. `"1 x NVIDIA A100 80GB, one rollout at a time"`. For a model behind an API, say so. Required, because the score depends on it |

## traces

Each turn has `waits`, one entry for the model and one for every other tool that took time:

```json
{
  "input": [{"type": "text", "text": "..."}],
  "output": "...",
  "waits": [
    {"for": "model", "seconds": 1.84, "at": 29, "steps": 46},
    {"for": "sam3", "seconds": 0.31, "at": 33, "steps": 8}
  ],
  "calls": [{"name": "run_code", "args": {"code": "..."}, "result": "...", "steps": [29, 41]}]
}
```

- `for`: `"model"`, or the tool's name. Every turn has at least one `"model"`.
- `seconds`: how long it took, as measured.
- `at`: the control steps the agent had used by then, counted as in `calls`.
- `steps`: how many steps the world went on, `seconds` × 25 rounded up. Fewer only if the episode ended meanwhile.

## states

As [for RoboDojo](../robodojo/SUBMIT.md#states-and-scenes), plus `waiting`: one `true` or `false` per row, `true` for the rows that passed while the agent was thinking. The rows that are `false` number `steps` + 1, as on the RoboDojo board. The 3D replay shows both, so one can watch what the agent missed.

## Scores

[`check.py`](../../check.py) prints the success rate and the score of each task, and how long the agent thought. The average is over all 250 samples.

## How we verify

- `check.py` compares `waits` with the recording, row by row: the world went on for as long as the agent took, and the robot kept its last command meanwhile.
- The rest is as [for RoboDojo](../robodojo/SUBMIT.md#how-we-verify-success).
- **We cannot check the seconds themselves.** We compare them with the length of the replies and with the hardware you name, and ask if they do not fit.
