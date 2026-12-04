"""Geometry of the second kick game (``Go2-Soccer-Kick-v1``). Single source of truth for its scene and rules.

Same frame as the other games: origin at the centre of the field, +x towards the goal the robot
attacks, +y to the left when facing it, metres. Changes from the first kick game (which used v1's
field, ``field_v1.py``):

* the field is twice as long and twice as wide: 12 m x 8 m; the goals are twice as wide too (1.2 m),
  so a shot from the same angle has the same chance as before
* the shooting line is at the start of the third nearest the goal (x = +2): kicks only count from
  behind it, and the robot's base may not cross it
* each goal has a net (back and sides) that stops the ball and the robot
* five cones on the first two thirds of the field, placed at random every episode, as before
* the robot, the ball and the cones all start anywhere on the first two thirds
"""

from .field import BALL_RADIUS, GOAL_HEIGHT, GOAL_POST_RADIUS, LINE_WIDTH  # noqa: F401  (re-exported)
from .field_v1 import CONE_COLLIDER_RADIUS, CONE_HEIGHT, CONE_RADIUS, SHOOTING_LINE_WIDTH  # noqa: F401

FIELD_LENGTH = 12.0
FIELD_WIDTH = 8.0
HALF_LENGTH = FIELD_LENGTH / 2.0
HALF_WIDTH = FIELD_WIDTH / 2.0

GOAL_WIDTH = 1.2
"""Inner distance between the posts of either goal [m] (twice v1's 0.6 m, with the field)."""
HALF_GOAL = GOAL_WIDTH / 2.0

GOAL_DEPTH = 0.5
"""How far the net reaches behind the goal line [m]."""
NET_THICKNESS = 0.03

GOAL_CENTER = (HALF_LENGTH, 0.0)
GOAL_POST_LEFT = (HALF_LENGTH, HALF_GOAL + GOAL_POST_RADIUS)
GOAL_POST_RIGHT = (HALF_LENGTH, -(HALF_GOAL + GOAL_POST_RADIUS))
OWN_GOAL_CENTER = (-HALF_LENGTH, 0.0)
OWN_GOAL_POST_LEFT = (-HALF_LENGTH, HALF_GOAL + GOAL_POST_RADIUS)
OWN_GOAL_POST_RIGHT = (-HALF_LENGTH, -(HALF_GOAL + GOAL_POST_RADIUS))

SHOOTING_LINE_X = HALF_LENGTH - FIELD_LENGTH / 3.0
"""x = +2: the start of the third nearest the goal. Kicks count only with the ball behind this line,
and the robot's base must stay behind it."""

BALL_REACH = 0.6
"""How far past the shooting line [m] the robot can still touch the ball without its base crossing."""

NUM_CONES = 5

# start areas, (min, max) per axis [m]: the first two thirds, clear of the lines
ROBOT_START_X = (-HALF_LENGTH + 0.8, SHOOTING_LINE_X - 0.5)
ROBOT_START_Y = (-HALF_WIDTH + 0.5, HALF_WIDTH - 0.5)
BALL_START_X = (-HALF_LENGTH + 0.8, SHOOTING_LINE_X - 0.4)
BALL_START_Y = (-HALF_WIDTH + 0.4, HALF_WIDTH - 0.4)
CONE_AREA_X = (-HALF_LENGTH + 0.8, SHOOTING_LINE_X - 0.4)
CONE_AREA_Y = (-HALF_WIDTH + 0.4, HALF_WIDTH - 0.4)

# smallest start distances between centres [m], so nothing starts touching (as in v1)
MIN_ROBOT_BALL = 0.8
MIN_ROBOT_CONE = 0.7
MIN_BALL_CONE = 0.4
MIN_CONE_CONE = 0.6
