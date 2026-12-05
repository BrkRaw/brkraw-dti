from brkraw_dti.transforms.dti import summarize_bvalues


def test_36_value_example():
    vals = [19.100188] * 6 + [1005.53 + i * (1039.64 - 1005.53) / 29 for i in range(30)]
    assert summarize_bvalues(vals) == "36 vol: 19.1 x6, 1005.5-1039.6 x30"


def test_multi_shell():
    vals = [0, 0, 700, 710, 2000, 2005]
    assert summarize_bvalues(vals) == "6 vol: 0.0 x2, 700.0-710.0 x2, 2000.0-2005.0 x2"


def test_many_shells_truncated():
    out = summarize_bvalues([0, 500, 1000, 2000, 3000, 4000])
    assert out == "6 vol: 0.0 x1, 500.0 x1, 1000.0 x1, +3 more"
    assert len(out) <= 80


def test_single_shell():
    assert summarize_bvalues([1000.0, 1000.0]) == "2 vol: 1000.0 x2"


def test_none_and_scalar():
    assert summarize_bvalues(None) is None
    assert summarize_bvalues(5) == "1 vol: 5.0 x1"
