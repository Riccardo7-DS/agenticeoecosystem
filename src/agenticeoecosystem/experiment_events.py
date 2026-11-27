"""The only eventcubes experiments may run on (output/eventcube/<event>), chosen 2026-11-05 from each cube's checks.json.

POSITIVE_EVENTS: real fires whose cube is complete (all checks pass, or only `acquisitions_predicted` fails, which is an
orbit-model artifact, not missing data). NEGATIVE_EVENTS: fire-free controls (60 days earlier) whose checks all pass.
Left out: cubes with missing downloads or event-step passes, no geostationary raster, or never built.
"""

POSITIVE_EVENTS = (
    # MSG/SEVIRI
    "EMSR527_6", "EMSR674_1", "EMSR676_1", "EMSR677_1", "EMSR686_1", "EMSR760_1",
    # MTG/FCI
    "EMSR832_1", "EMSR833_1", "EMSR833_2", "EMSR834_1", "EMSR835_1",
    "EMSR836_1", "EMSR836_4", "EMSR836_5", "EMSR836_6",
    "EMSR837_2", "EMSR837_3", "EMSR837_5", "EMSR837_6", "EMSR837_7", "EMSR837_8", "EMSR837_9",
    "EMSR837_11", "EMSR837_14", "EMSR837_16", "EMSR837_17",
)
NEGATIVE_EVENTS = (
    "EMSR527_6NEG60", "EMSR674_1NEG60", "EMSR676_1NEG60", "EMSR677_1NEG60",
    "EMSR832_1NEG60", "EMSR833_1NEG60", "EMSR834_1NEG60", "EMSR835_1NEG60", "EMSR836_1NEG60",
)
EXPERIMENT_EVENTS = POSITIVE_EVENTS + NEGATIVE_EVENTS


def require_experiment_events(events: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError naming every event in `events` that is not in EXPERIMENT_EVENTS."""
    rejected = [e for e in events if e not in EXPERIMENT_EVENTS]
    if rejected:
        raise ValueError(f"eventcube(s) {rejected} are not approved for experiments; "
                         f"allowed: agenticeoecosystem/experiment_events.py")
