import pandas as pd

from activetigger.functions import has_model_label


def test_multiclass_drops_excluded_and_missing():
    gs = pd.Series(["A", "B", "C", None])
    assert has_model_label(gs, ["A", "B"], multilabel=False).tolist() == [True, True, False, False]


def test_multilabel_keeps_rows_with_a_known_label():
    gs = pd.Series(["A|C", "C", "B", None])
    assert has_model_label(gs, ["A", "B"], multilabel=True).tolist() == [True, False, True, False]
