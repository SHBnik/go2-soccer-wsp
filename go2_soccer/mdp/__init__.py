"""MDP terms of the Go2 soccer task.

The names listed in ``__init__.pyi`` are loaded lazily (Isaac Lab reads task configs before the
simulator starts, so nothing heavy may be imported here). Any name not defined in this package
falls back to ``isaaclab.envs.mdp``.
"""

from isaaclab.utils.module import lazy_export

lazy_export()
