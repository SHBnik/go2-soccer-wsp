"""Geometry of the v1 game (``Go2-Soccer-Goal-v1``). Single source of truth for its scene and rules.

Same frame and field size as v0 (see ``field.py``): origin at the centre of the field, +x towards
the goal the robot attacks, +y to the left when facing it, metres. What changes in v1:

* a goal at each end, both half as wide as the v0 goal; the one at ``x = -3`` is the robot's own goal
* a shooting line on the halfway line: the robot plays on its own half (``x < 0``) only
* five traffic cones on the robot's half, placed at random every episode
* the robot, the ball and the cones all start anywhere on the robot's half
"""

from .field import (  # noqa: F401  (re-exported: the parts of the field that v1 keeps)
    BALL_RADIUS,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_HEIGHT,
    GOAL_POST_RADIUS,
    HALF_LENGTH,
    HALF_WIDTH,
    LINE_WIDTH,
)

GOAL_WIDTH = 0.6
"""Inner distance between the posts of either goal [m] (half of v0's 1.2 m)."""

HALF_GOAL = GOAL_WIDTH / 2.0

GOAL_CENTER = (HALF_LENGTH, 0.0)
"""Centre of the mouth of the goal the robot attacks, (x, y) [m]."""

GOAL_POST_LEFT = (HALF_LENGTH, HALF_GOAL + GOAL_POST_RADIUS)
GOAL_POST_RIGHT = (HALF_LENGTH, -(HALF_GOAL + GOAL_POST_RADIUS))

OWN_GOAL_CENTER = (-HALF_LENGTH, 0.0)
"""Centre of the mouth of the robot's own goal, (x, y) [m]."""

OWN_GOAL_POST_LEFT = (-HALF_LENGTH, HALF_GOAL + GOAL_POST_RADIUS)
"""The +y post of the own goal (on the robot's left when it faces the goal it attacks)."""
OWN_GOAL_POST_RIGHT = (-HALF_LENGTH, -(HALF_GOAL + GOAL_POST_RADIUS))

SHOOTING_LINE_X = 0.0
"""The shooting line is the halfway line. The robot's base must stay at ``x < SHOOTING_LINE_X``."""

SHOOTING_LINE_WIDTH = 0.08
"""Painted width of the shooting line [m] (wider than the other lines, and red)."""

BALL_REACH = 0.6
"""How far past the shooting line [m] the robot can still touch the ball without its base crossing."""

NUM_CONES = 5
CONE_RADIUS = 0.12
"""Base radius of the drawn cone [m]."""
CONE_HEIGHT = 0.32
"""Height of a cone [m]."""
CONE_COLLIDER_RADIUS = 0.10
"""Radius of the cylinder the physics uses for a cone [m]. The physics backend has no cone shape, so
a cone collides as a cylinder about as wide as the cone is at ball height."""

# start areas, (min, max) per axis [m]: all on the robot's half, clear of the lines
ROBOT_START_X = (-HALF_LENGTH + 0.4, SHOOTING_LINE_X - 0.4)
ROBOT_START_Y = (-HALF_WIDTH + 0.4, HALF_WIDTH - 0.4)
BALL_START_X = (-HALF_LENGTH + 0.3, SHOOTING_LINE_X - 0.3)
BALL_START_Y = (-HALF_WIDTH + 0.3, HALF_WIDTH - 0.3)
CONE_AREA_X = (-HALF_LENGTH + 0.4, SHOOTING_LINE_X - 0.4)
CONE_AREA_Y = (-HALF_WIDTH + 0.3, HALF_WIDTH - 0.3)

# smallest start distances between centres [m], so nothing starts touching
MIN_ROBOT_BALL = 0.8
MIN_ROBOT_CONE = 0.7
MIN_BALL_CONE = 0.4
MIN_CONE_CONE = 0.6
