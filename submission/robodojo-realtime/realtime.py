"""Lets RoboDojo's world go on while the agent thinks. For the real-time board; needs recorder.py next to it.

    recorder = Recorder(env, "RoboDojo/Assets")   # after the scene is reset, before the first action
    world = Realtime(env, recorder)               # from here on every env.take_action() is recorded by itself

    while not world.ended:
        observation = env.get_obs()
        with world.wait():                        # around every call of the model
            reply = agent(observation)
        first, calls = world.steps, []
        if not world.ended:                       # the episode can end while the agent thinks: the reply is too late
            carry_out(reply)                      # env.take_action(...) as often as it needs
            calls = [{..., "steps": [first, world.steps]}]
        turn = {..., "waits": world.waits(), "calls": calls}

A tool that takes time (SAM3, a planner, a second model) gets its own `with world.wait("sam3"):` where it is called.

How it works: a wait is measured, and once the answer is there the simulator runs on for as long, 25 control steps a second,
rounded up. The robot keeps its last command meanwhile. So what the agent does next meets the world as it is by then, and a
simulator that is slower than real time changes nothing. These steps are recorded like all others and marked in `waiting`.
They do not count as steps: RoboDojo's step limit is for what the robot does, and `world.steps` leaves them out.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager

import numpy as np

HZ = 25  # RoboDojo's control steps per second


def steps_of(seconds):
    """How many control steps the world goes on in this time. check.py counts the same way."""
    return math.ceil(round(seconds * HZ, 6))


class Realtime:
    def __init__(self, env, recorder):
        self.env, self.recorder = env, recorder
        self.last, self.turn = None, []
        self.act = env.take_action_batch  # take_action() goes through it too
        before = getattr(self.act, "__self__", None)
        if isinstance(before, Realtime):  # RoboDojo's client runs one layout after another in the same environment
            self.act = before.act
        recorder.waiting = [False]
        env.take_action_batch = self._act

    @property
    def steps(self):
        """The control steps the agent used so far, without those that passed while it was thinking."""
        return int(self.env.take_action_cnt[0])

    @property
    def ended(self):
        return bool(self.env.end_flag[0]) or 0 in self.env.unstable_envs

    @contextmanager
    def wait(self, what="model"):
        """Measures what happens inside, retries and errors included, then lets the world go on for as long."""
        began = time.perf_counter()
        try:
            yield
        finally:
            self.spend(time.perf_counter() - began, what)

    def spend(self, seconds, what="model"):
        """Lets the world go on for a time that was measured elsewhere. Returns the control steps it took."""
        if self.ended:
            return 0
        seconds = round(float(seconds), 3) or (0.001 if seconds > 0 else 0.0)  # no reply takes no time at all
        entry = {"for": what, "seconds": seconds, "at": self.steps, "steps": 0}
        self.turn.append(entry)
        if self.last is None:
            self.last = self._start()
        for _ in range(steps_of(entry["seconds"])):
            if self.ended:
                break
            used = self.env.take_action_cnt[0]
            self.env.take_action_cnt[0] = used - 1  # the simulator counts it again: this step is not the agent's
            try:
                self.act([self.last], [0])
            finally:
                self.env.take_action_cnt[0] = used
            self.recorder.step(self.last, waiting=True)
            entry["steps"] += 1
        return entry["steps"]

    def waits(self):
        """This turn's waits, for the trace. The next turn begins with none."""
        done, self.turn = self.turn, []
        return done

    def _act(self, actions, env_idx_list=None):
        before = self.steps
        self.act(actions, env_idx_list)
        if self.steps > before:  # past the end RoboDojo ignores it
            self.last = {k: np.array(v, dtype=float) for k, v in actions[0].items()}
            self.recorder.step(self.last)

    def _start(self):
        """Before the first action: the joints and the gripper openings (0 to 1) as the reset left them."""
        manager, action = self.env.robot_manager, {}
        for robot in manager.robot_list:
            if robot.type != "target":
                continue
            low, high = robot.gripper_scale
            opening = (float(manager.get_end_effector_real_val(robot, [0])[0][0]) - low) / (high - low)
            opening = opening if robot.gripper_move["sign"] == 1 else 1 - opening
            action[manager.process_name(robot.arm_name)] = manager.get_joint(robot, [0])[0]
            action[manager.process_name(robot.gripper_name)] = [min(1.0, max(0.0, opening))]
        return action
