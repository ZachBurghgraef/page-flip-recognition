"""Every declared Data Pipeline feeds every registered Architecture, with no data (#12).

The Data Pipelines are the ones the declarations under `experiments/` declare;
the Architectures are the ones `load_architectures` registers. Both lists are
read when the tests are collected, so a new declaration or Architecture is
tested here with no test code of its own. The Frames are the committed fixture
Frames, so CI needs no `data/` or `outputs/` folder.

What only real data can tell, whether each declaration's finalized Dataset
Variant exists and fits, is the `integration` test at the end: CI deselects it,
and `check` covers it when an Experiment is submitted.
"""

import pathlib

import pytest
import torch
from ml_framework.architectures import ARCHITECTURES, SearchSpace
from ml_framework.experiments import ExperimentDeclaration, pass_forward
from ml_framework.pipelines import BuiltPipeline
from ml_framework.testing import sample_search_space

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
# Points drawn from each Search Space; enough to reach both ends of a small Choice.
SEARCH_SPACE_POINTS = 5

PAIRS = [
    pytest.param(path, str(name), id=f"{path.stem}-{name}")
    for path in EXPERIMENTS
    for name in sorted(ArchitectureName)
]


def _pipeline(declaration: ExperimentDeclaration, architecture: str) -> BuiltPipeline:
    """Build the declared Data Pipeline, skipping an Architecture of another rank."""
    built = declaration.data_pipeline.build().build()
    rank = ARCHITECTURES[architecture].input_rank
    if len(built.output_shape.tensor_shape) != rank:
        pytest.skip(
            f"{architecture} takes rank-{rank} examples; this Data Pipeline gives "
            f"{built.output_shape.tensor_shape}"
        )
    return built


def _batch(built: BuiltPipeline, *, training: bool) -> torch.Tensor:
    run = built.training if training else built.evaluation
    return torch.stack([run(frame) for frame in FRAMES])


@pytest.mark.parametrize(("path", "architecture"), PAIRS)
@pytest.mark.parametrize("training", [True, False], ids=["training", "evaluation"])
def test_every_declared_pipeline_feeds_every_architecture(
    path: pathlib.Path, architecture: str, *, training: bool
) -> None:
    """Two fixture Frames through either variant give one Flip logit each."""
    built = _pipeline(load(path), architecture)
    input_shape = built.output_shape.tensor_shape

    result = pass_forward(
        ARCHITECTURES[architecture],
        _batch(built, training=training),
        input_shape=input_shape,
        num_outputs=NUM_OUTPUTS,
    )

    assert result.batch_shape == (len(FRAMES), *input_shape)
    assert result.output_shape == (len(FRAMES), NUM_OUTPUTS)


@pytest.mark.parametrize(("path", "architecture"), PAIRS)
def test_every_search_space_point_builds_for_every_declared_pipeline(
    path: pathlib.Path, architecture: str
) -> None:
    """Points a Study could draw build networks that take the pipeline's Frames.

    The declaration's own Architecture is sampled from its narrowed Search
    Space; any other from its default.
    """
    declaration = load(path)
    built = _pipeline(declaration, architecture)
    search_space: SearchSpace = (
        declaration.resolved_search_space()
        if declaration.architecture == architecture
        else ARCHITECTURES[architecture].search_space
    )
    batch = _batch(built, training=False)

    for point in sample_search_space(search_space, n_points=SEARCH_SPACE_POINTS):
        result = pass_forward(
            ARCHITECTURES[architecture],
            batch,
            input_shape=built.output_shape.tensor_shape,
            num_outputs=NUM_OUTPUTS,
            hyperparameters=point,
        )
        assert result.output_shape == (len(FRAMES), NUM_OUTPUTS), point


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
