import importlib

import pytest

MODULES = [
    "page_flip_recognition",
    "page_flip_recognition.architectures.test_net",
    "page_flip_recognition.data_loaders.get_data_helpers",
    "page_flip_recognition.data_loaders.processing_pipelines",
    "page_flip_recognition.data_loaders.training_helpers",
    "page_flip_recognition.training_loops.objective",
    "page_flip_recognition.training_loops.optimize",
    "page_flip_recognition.training_loops.train",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_from_package_root(module):
    importlib.import_module(module)
