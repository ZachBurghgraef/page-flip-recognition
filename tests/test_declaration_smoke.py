"""CI smoke tests with no data (#12): declarations and the Architecture contract.

Each declaration under `experiments/` is smoke-checked with its own Data
Pipeline and Architecture only, on two committed fixture Frames: no pair that
no declaration names is ever built. Every Architecture page-flip registers is
held to the ML Framework's Architecture contract. Both lists are read when the
tests are collected, so a new declaration or Architecture is tested with no
test code of its own, and CI needs no `data/` or `outputs/` folder.

What only real data can tell, whether each declaration's finalized Dataset
Variant exists and fits, is the `integration` test at the end: CI deselects it,
and `check` covers it when an Experiment is submitted.
"""

import pathlib

import pytest
from ml_framework.architectures import ARCHITECTURES
from ml_framework.experiments import smoke_check
from ml_framework.testing.architectures import assert_architecture_contract

from page_flip_recognition import paths
from page_flip_recognition.experiment import ArchitectureName, check, load
from page_flip_recognition.training_components import NUM_OUTPUTS

EXPERIMENTS = sorted((paths.REPO_ROOT / "experiments").glob("*.py"))
FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "source_dataset"
# One Flip and one Not-flip fixture Frame: a batch of two.
FRAMES = (
    FIXTURE / "training" / "flip" / "0001_000000001.jpg",
    FIXTURE / "training" / "notflip" / "0005_000000001.jpg",
)


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda path: path.stem)
def test_every_declaration_smoke_checks_on_fixture_frames(path: pathlib.Path) -> None:
    """It parses, and two Frames through its own pipeline and Architecture give logits.

    `smoke_check` runs both pipeline variants and builds the Architecture at
    one point inside the declaration's narrowed Search Space.
    """
    declaration = load(path)

    result = smoke_check(declaration, FRAMES, num_outputs=NUM_OUTPUTS)

    assert result.batch_shape == (len(FRAMES), *result.input_shape)
    assert result.output_shape == (len(FRAMES), NUM_OUTPUTS)


@pytest.mark.parametrize("name", sorted(ArchitectureName))
def test_every_architecture_page_flip_registers_passes_the_contract(
    name: str,
) -> None:
    """Every Architecture a declaration may name, on its own example input."""
    assert_architecture_contract(ARCHITECTURES[name], num_outputs=NUM_OUTPUTS)


@pytest.mark.integration
@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda path: path.stem)
def test_every_declaration_passes_check_on_its_finalized_variant(
    path: pathlib.Path,
) -> None:
    """One real batch of each declared Experiment, from page-flip's own stores."""
    if not paths.PROJECT_STORE_ROOT.is_dir():
        pytest.skip(f"No Project store at {paths.PROJECT_STORE_ROOT}")

    result = check(load(path))

    assert result.output_shape[1:] == (NUM_OUTPUTS,)
