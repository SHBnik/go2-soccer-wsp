"""The game's parameters as numbers, served to the agent one section at a time (``get_env_info``).

Copied from ``go2_soccer/field_kick_v1.py`` and ``go2_soccer/soccer_kick_v1_env_cfg.py`` (the game the
networks were trained on, ``Go2-Soccer-Kick-v1``). The harness only describes the game: it cannot change it.
"""

INPUTS = [
    # (index range, name, meaning, scale applied before the network sees it)
    ("0-1", "ball_pos", "ball position relative to the robot, robot heading frame (x forward, y left) [m]", 0.25),
    ("2-3", "ball_vel", "ball velocity over the ground, robot heading frame [m/s]", 0.5),
    ("4-7", "goal_posts", "target goal's left post (x, y) then right post (x, y), relative to the robot, heading frame [m]", 0.25),
    ("8-11", "own_goal_posts", "own goal's left post (x, y) then right post (x, y), relative, heading frame [m]", 0.25),
    ("12-21", "cones", "the 5 cones (x, y) each, relative, heading frame, nearest cone first [m]", 0.25),
    ("22", "line", "how far the robot's base is behind the shooting line x = +2 along the field's x axis "
                   "(positive on its own side, 0 on the line) [m]", 0.25),
    ("23-24", "base_lin_vel", "robot base velocity in its own frame (forward, sideways) [m/s]", 1.0),
    ("25", "base_ang_vel", "robot turning rate about the vertical [rad/s]", 1.0),
    ("26-28", "last_command", "the walking command of the previous decision, after clamping (forward, sideways, turning)", 1.0),
    ("29", "kicks_left", "kicks left this game as a fraction of 3 (1, 0.667, 0.333, 0)", 1.0),
    ("30", "kicking", "1 while a kick is under way (walking commands are ignored then), else 0", 1.0),
]

SECTIONS = {
    "network": {
        "architecture": "31 inputs -> Linear(31,128) -> ReLU -> Linear(128,128) -> ReLU -> Linear(128,4) -> 4 outputs",
        "layer0": "weight [128 rows (hidden1 neurons) x 31 cols (inputs)], bias [128]",
        "layer1": "weight [128 rows (hidden2 neurons) x 128 cols (hidden1 neurons)], bias [128]",
        "layer2": "weight [4 rows (outputs) x 128 cols (hidden2 neurons)], bias [4]",
        "convention": "out = weight @ in + bias; row r of a weight matrix holds neuron r's incoming weights",
        "parameters": 21124,
        "the network is called": "10 times per second (one decision every 0.1 s); its outputs go to a frozen walking-and-kicking controller",
    },
    "observations": {
        "count": 31,
        "inputs (value seen = physical value x scale)": [
            {"indices": i, "name": n, "meaning": m, "scale": s} for i, n, m, s in INPUTS
        ],
        "notes": "No noise is added. Everything is relative to the robot and rotated by its heading only.",
    },
    "actions": {
        "outputs": [
            {"index": 0, "name": "forward", "meaning": "walking speed command forward [m/s], clamped to [-1, 1]"},
            {"index": 1, "name": "sideways", "meaning": "walking speed command to the left [m/s], clamped to [-1, 1]"},
            {"index": 2, "name": "turning", "meaning": "turning rate command, counter-clockwise [rad/s], clamped to [-1, 1]"},
            {"index": 3, "name": "kick", "meaning": "a kick starts when this output is > 0 AND the ball lies in the kick zone "
             "AND the ball is behind the shooting line AND kicks are left AND no kick is under way"},
        ],
        "kick zone": "ball centre 0.36 to 0.50 m in front of the robot's base and 0 to 0.25 m to its right (heading frame: "
                     "x in [0.36, 0.50], y in [-0.25, 0.0]), in front of the right front leg",
        "kick": "lasts 0.6 s: the robot stands and the frozen controller kicks with the right front leg; up to 3 kicks per game",
        "walking controller": "frozen network (not editable) that turns the 4 outputs into joint targets at 50 Hz",
    },
    "field": {
        "frame": "origin at the field centre, +x towards the goal the robot attacks, +y to the left, metres",
        "size": "12 m long (x from -6 to +6) x 8 m wide (y from -4 to +4)",
        "target goal": "centre (6, 0); posts at (6, +0.64) and (6, -0.64); 1.2 m wide inside; 0.5 m high; net 0.5 m deep",
        "own goal": "centre (-6, 0); posts at (-6, +0.64) and (-6, -0.64)",
        "shooting line": "x = +2 (red). Kicks count only with the ball behind it; the robot's base crossing it ends the game",
        "ball": "radius 0.10 m, mass 0.3 kg, rolling drag 0.2 (v(t) = v0 exp(-0.2 t))",
        "cones": "5 cones, radius 0.12 m, height 0.32 m; they can be bumped",
    },
    "start_layout": {
        "robot": "x in [-5.2, 1.5], y in [-3.5, 3.5], random heading",
        "ball": "x in [-5.2, 1.6], y in [-3.6, 3.6]",
        "cones": "x in [-5.2, 1.6], y in [-3.6, 3.6]",
        "minimum start distances": "robot-ball 0.8 m, robot-cone 0.7 m, ball-cone 0.4 m, cone-cone 0.6 m",
        "randomness": "every game gets a new random layout; tries always use the same 200 layouts (training seed 0)",
    },
    "endings": {
        "goal_scored": "the ball enters the target goal and its last touch was a kick (the only success)",
        "own_goal": "the ball enters the robot's own goal",
        "goal_pushed": "the ball enters the target goal but its last touch was the robot's body, not a kick",
        "ball_out": "the ball leaves the field",
        "ball_short": "the ball can no longer reach the goal: it stopped (or will stop) short and no kick can reach it "
                      "(beyond the line by more than 0.6 m, or no kicks left)",
        "line_crossed": "the robot's base crossed the shooting line x = +2",
        "robot_in_goal": "the robot entered either goal",
        "stalled": "the robot barely moved for 2 s while the ball was still",
        "robot_fell": "the robot's trunk tilted more than 1 rad",
        "robot_out": "the robot left the field by more than 1 m",
        "time_out": "30 s passed",
        "priority": "if several fire on the same step, the first in this list counts",
    },
    "rewards": {
        "note": "what the network was trained on with PPO; here only the goal rate is scored",
        "goal": 50, "goal_pushed": -10, "own_goal": -50,
        "ball_to_goal": "+4 per metre the ball gets closer to the goal centre",
        "kick_distance": "+6 more per metre a kick carries the ball closer",
        "approach_spot": "+2 per metre closer to the kicking spot (0.43 m behind the ball, 0.12 m left of the goal-ball line)",
        "kick_hit": 3, "kick_aim": "2 x cos(angle between kick direction and the ball-to-goal direction)",
        "kick_clear_shot": 2, "kick_missed": -3, "cone_touch": "-2 per second",
        "ball_out": -10, "ball_short": -10, "line_crossed": -20, "robot_in_goal": -10, "stalled": -10,
        "robot_fell": -20, "robot_out": -10, "time": "-0.2 per second", "command_rate": "-0.02 x squared change of command",
    },
    "timing": {"decision period": "0.1 s", "game length": "at most 30 s (300 decisions)", "physics": "200 Hz"},
}


def section(name: str) -> dict:
    if name not in SECTIONS:
        raise KeyError(name)
    return SECTIONS[name]
