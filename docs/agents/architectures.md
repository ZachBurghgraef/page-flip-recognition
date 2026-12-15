# Adding an Architecture

An **Architecture** is a network family (ML Framework glossary). The only contract the ML Framework sets is shape: it is built from the per-example `input_shape` its Data Pipeline outputs and the `num_outputs` the Project asks for, and it maps `(batch, *input_shape)` to `(batch, num_outputs)`. How it is trained is the Project's choice, not the Architecture's.

## Steps

1. Add a module to `packages/ml-framework/src/ml_framework/architectures/` if the Architecture is reusable, or to the Project's own architectures package if it is not.
2. Subclass `ml_framework.architectures.Architecture` and declare:
   - `name`: a unique registry name, such as `"baseline_cnn"`;
   - `unit`: the `Unit` it takes (`Unit.ITEM` or `Unit.GROUP`);
   - `input_rank`: the rank of one example, such as `3` for `(channels, height, width)`;
   - `search_space`: its default `SearchSpace`. Every key must be either one of its own hyperparameters or one of `training_keys` (`learning_rate`, `weight_decay`, `batch_size`). Registration refuses anything else, which catches typos.
   - `neural_network`, only if it is not a neural network. It defaults to `True`, which is right for anything that builds a torch network; a classical model sets it `False`. Experiment declarations refuse cross-validation for a neural network (ML Framework ADR 0007).
3. Implement `build_network(self, input_shape, num_outputs, <own hyperparameters with defaults>)` and return an `nn.Module`. Depth and width are hyperparameters. A different family is a different Architecture. Construction runs a blank batch through the network and raises if the output shape is wrong.
4. Decorate the class with `@register_architecture`.
5. Check that `Architecture.example_input()` fits it: a random batch of two, 16 along every axis of `input_rank`. If it doesn't, set `example_input_shape` to one example's shape. The Architecture contract (`ml_framework.testing.architectures.assert_architecture_contract`) runs the network on it at its defaults and at sampled points of its Search Space, in both packages' suites, with no test code of its own.

Do not put a loss, optimizer or metrics in the Architecture. The Project injects them as `TrainingComponents` (`ml_framework.training.components`), and page-flip's are in `src/page_flip_recognition/training_components.py`.

## How it is found

`load_architectures(package=None)` always imports every module of `ml_framework.architectures`, and also of `package` when given. Importing a module runs its decorator, so a module that nothing imports still registers. A Project with Architectures of its own passes its package.

`test_architecture_registry.py` fails if a ML Framework Architecture is missing its decorator or reuses a taken name. A Project that keeps its own Architectures adds the same check for its package: `assert unregistered_architectures(its_package) == []`.
