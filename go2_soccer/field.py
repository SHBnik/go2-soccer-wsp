"""Geometry of the soccer field. Single source of truth for the scene and for the game rules.

All positions are in the environment frame: the origin is the centre of the field, +x points at
the goal, +y to the left when facing the goal, z is up. Lengths are in metres.

These are constants on purpose: the scene (lines, posts) and the rules (goal, out of field) are both
derived from them, so they cannot drift apart. Changing one changes the game, which means a new task
version.
"""

FIELD_LENGTH = 6.0
"""Field size along x [m]. The goal line the robot attacks is at ``x = +FIELD_LENGTH / 2``."""

FIELD_WIDTH = 4.0
"""Field size along y [m]."""

GOAL_WIDTH = 1.2
"""Inner distance between the two goal posts [m]."""

GOAL_HEIGHT = 0.5
"""Height of the posts and of the crossbar [m]."""

GOAL_POST_RADIUS = 0.04
"""Radius of the goal posts [m]."""

BALL_RADIUS = 0.10
"""Ball radius [m]."""

LINE_WIDTH = 0.05
"""Width of the painted lines [m]."""

HALF_LENGTH = FIELD_LENGTH / 2.0
HALF_WIDTH = FIELD_WIDTH / 2.0
HALF_GOAL = GOAL_WIDTH / 2.0

GOAL_CENTER = (HALF_LENGTH, 0.0)
"""Centre of the goal mouth on the goal line, (x, y) [m]."""

GOAL_POST_LEFT = (HALF_LENGTH, HALF_GOAL + GOAL_POST_RADIUS)
"""Centre of the left post (the +y one), (x, y) [m]."""

GOAL_POST_RIGHT = (HALF_LENGTH, -(HALF_GOAL + GOAL_POST_RADIUS))
"""Centre of the right post (the -y one), (x, y) [m]."""
