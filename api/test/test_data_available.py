import pandas as pd

from activetigger.data import Data


def test_imported_evalset_does_not_reduce_the_available_rows(tmp_path):
    corpus = pd.DataFrame(
        {"id_external": [str(i) for i in range(10)], "text": "t"},
        index=[str(i) for i in range(10)],
    )
    corpus.to_parquet(tmp_path / "data_all.parquet")
    corpus.iloc[:4].to_parquet(tmp_path / "train.parquet")
    # test set drawn from the corpus, valid set imported from another file
    corpus.iloc[4:6].to_parquet(tmp_path / "test.parquet")
    imported = pd.DataFrame(
        {"id_external": [f"v{i}" for i in range(20)], "text": "t"},
        index=[f"imported-{i}" for i in range(20)],
    )
    imported.to_parquet(tmp_path / "valid.parquet")

    data = Data(
        tmp_path,
        tmp_path / "data_all.parquet",
        tmp_path / "features.parquet",
        tmp_path / "train.parquet",
        tmp_path / "valid.parquet",
        tmp_path / "test.parquet",
    )
    assert data.n_available == 4
