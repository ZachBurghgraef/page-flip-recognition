"""Page-flip injects its own loss, optimizer and metric set into the Architecture."""

from page_flip_recognition.data_loaders.training_helpers import ARCHITECTURE_INPUT
from page_flip_recognition.training_components import TRAINING_COMPONENTS


def test_page_flip_trains_with_bce_adamw_and_the_binary_metric_set() -> None:
    """The components it chose, by name, as a run would record them."""
    description = TRAINING_COMPONENTS.description()

    assert {role: part["name"] for role, part in description.items()} == {
        "loss": "bce_with_logits",
        "optimizer": "adamw",
        "metrics": "binary_classification",
    }


def test_every_architecture_gets_the_pipelines_shape_and_one_flip_logit() -> None:
    """A grey 512x512 Frame in, as (channels, height, width); one output."""
    assert ARCHITECTURE_INPUT == {"input_shape": (1, 512, 512), "num_outputs": 1}
