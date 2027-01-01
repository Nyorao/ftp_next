"""Configs and checkpoints written before the 2026-12-02 cleanup still load."""
import pytest

from levelkey.config import RETIRED_PARAMETERS, RETIRED_SWITCHES, ExperimentConfig


def saved_before_cleanup(**overrides):
    """A config dict as the old code wrote it for an A/KV-pos/NB-pos/JOINT-pos run."""
    values = ExperimentConfig(root_path="/data").to_dict()
    values.update(RETIRED_SWITCHES)
    values.update({name: 0.5 for name in RETIRED_PARAMETERS})  # any value: the arm was off
    values.update(overrides)
    return values


def test_retired_keys_at_off_values_are_dropped():
    cfg = ExperimentConfig.from_dict(saved_before_cleanup()).validate()
    assert set(cfg.to_dict()) == set(ExperimentConfig(root_path="/data").to_dict())


@pytest.mark.parametrize("switch, value", [("internal_text", "text"), ("reference_gt", True),
                                           ("case_reference", "middle"), ("region_weight", 0.1)])
def test_retired_arm_that_was_on_is_refused(switch, value):
    with pytest.raises(ValueError, match="removed on 2026-12-02"):
        ExperimentConfig.from_dict(saved_before_cleanup(**{switch: value}))


@pytest.mark.parametrize("key, value", [("row_module", "column"), ("row_column_weight", 0.1)])
def test_stopped_arms_name_the_commit_that_still_runs_them(key, value):
    values = ExperimentConfig(root_path="/data").to_dict()
    assert key not in values
    with pytest.raises(ValueError, match="5ff4725"):
        ExperimentConfig.from_dict({**values, key: value})
