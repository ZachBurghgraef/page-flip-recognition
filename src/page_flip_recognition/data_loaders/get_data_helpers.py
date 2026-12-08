"""List the Source Dataset's Frames in the provider's Split."""

import pathlib

import pandas as pd

# assuming running from root


def get_data_path_from_dir(relative_path: pathlib.Path) -> pd.Series:
    """Return the path of every file in a directory as a pd.Series."""
    return pd.Series(list(relative_path.iterdir()))


def get_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) from data/raw/images, in the provider's own Split.

    Each DataFrame has an `images` column of Frame paths and a `labels` column:
    1 for Flip, 0 for Not-flip.
    """
    base_path = pathlib.Path("data/raw/images")
    raw_test_flip = get_data_path_from_dir(base_path / r"testing/flip")
    raw_test_notflip = get_data_path_from_dir(base_path / r"testing/notflip")
    raw_train_flip = get_data_path_from_dir(base_path / r"training/flip")
    raw_train_notflip = get_data_path_from_dir(base_path / r"training/notflip")
    train_df = pd.DataFrame(
        {
            "images": pd.concat([raw_train_flip, raw_train_notflip], ignore_index=True),
            "labels": pd.concat(
                [
                    pd.Series(1, index=raw_train_flip.index),
                    pd.Series(0, index=raw_train_notflip.index),
                ],
                ignore_index=True,
            ),
        }
    )
    test_df = pd.DataFrame(
        {
            "images": pd.concat([raw_test_flip, raw_test_notflip], ignore_index=True),
            "labels": pd.concat(
                [
                    pd.Series(1, index=raw_test_flip.index),
                    pd.Series(0, index=raw_test_notflip.index),
                ],
                ignore_index=True,
            ),
        }
    )

    return train_df, test_df
