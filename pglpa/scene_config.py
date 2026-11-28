"""The physical setup: the table's tag map and the objects' tags (plan §1, §5). Values marked MEASURE are not
measured yet (11/27): fill them with a tape once the tags are on the table and the objects. Every trial's meta.json
records this file's values, so a later change never silently rewrites an old trial.
"""
from __future__ import annotations

from dataclasses import asdict

from .perception.apriltag import ColorSpec, ObjectSpec, TableSpec
from .types import CollisionProxy

# MEASURE: the corner tags' centres (tag 0 at the origin, x along tag 0 -> tag 1), and from a tag centre out to the
# table's edges. Printed corner tags are 80 mm (print/pglpa_tags.pdf page 1).
TABLE = TableSpec(tag_size=0.08, edge_offset=0.06,
                  corners_W={0: (0.0, 0.0), 1: (1.2, 0.0), 2: (1.2, 0.6), 3: (0.0, 0.6)})

# tag id -> object. Object tags are 30 mm on the sheet (page 2); 40 mm reads more reliably at the far end of the
# table (11/27 synthetic: a 40 mm tag 1.4 m away was missed at 1280x720). The object's origin is its proxy's
# centre; tag_offset is centre -> tag (a tag flat on top: (0, 0, half height)). MEASURE each object; mass and friction ranges come from the language model by label (llm.physics_ranges)
# unless written here.
OBJECTS: dict[int, ObjectSpec] = {
    10: ObjectSpec("wooden block", CollisionProxy("box", (0.025, 0.025, 0.025)), 0.03, tag_offset=(0, 0, 0.025)),
    11: ObjectSpec("plastic knife", CollisionProxy("box", (0.09, 0.01, 0.005)), 0.03, tag_offset=(0, 0, 0.005)),
    12: ObjectSpec("glass of water", CollisionProxy("cylinder", (0.04, 0.06)), 0.03, tag_offset=(0, 0, 0.06),
                   protected=True),
    13: ObjectSpec("plush toy", CollisionProxy("box", (0.06, 0.05, 0.08)), 0.03, tag_offset=(0, 0, 0.08),
                   protected=True),
    # balls carry no tag: found by colour (MEASURE the HSV range on the real ball under the lab's light)
    "tennis_ball": ColorSpec("tennis ball", CollisionProxy("sphere", (0.0335,)), (25, 80, 80), (45, 255, 255)),
}


def body_id(key) -> str:
    """The belief id of an OBJECTS key: tag ids become 'tag<id>', colour objects keep their name."""
    return key if isinstance(key, str) else f"tag{key}"


def id_of(label: str) -> str:
    keys = [k for k, s in OBJECTS.items() if s.label == label]
    if len(keys) != 1:
        raise KeyError(f"object {label!r}: {len(keys)} entries in scene_config.OBJECTS")
    return body_id(keys[0])


def with_llm_physics(objects: dict[int, ObjectSpec]) -> dict[int, ObjectSpec]:
    """Fill mass and friction ranges from the language model's cached answer per label."""
    from . import llm
    for spec in objects.values():
        ph = llm.physics_ranges(spec.label)
        spec.mass_range, spec.friction_range = tuple(ph["mass"]), tuple(ph["friction"])
    return objects


def describe() -> dict:
    return {"table": asdict(TABLE), "objects": {str(i): {**asdict(s), "geom": asdict(s.geom)} for i, s in OBJECTS.items()}}
