import pytest

from tcp.core.eval.stats import a12, a12_magnitude, compare


def test_a12_by_hand():
    assert a12([1, 2, 3], [1, 2, 3]) == 0.5
    assert a12([4, 5], [1, 2]) == 1.0
    assert a12([1, 2], [4, 5]) == 0.0
    assert a12([2, 1], [1]) == 0.75  # 2 > 1 counts 1, the tie 1 = 1 counts half: 1.5 / 2
    with pytest.raises(ValueError):
        a12([], [1])


@pytest.mark.parametrize(
    "value, label",
    [
        (0.5, "negligible"),
        (0.55, "negligible"),
        (0.6, "small"),
        (0.67, "medium"),
        (0.3, "medium"),
        (0.8, "large"),
    ],
)
def test_a12_magnitudes(value, label):
    assert a12_magnitude(value) == label


def test_compare_identical_rankers():
    out = compare([0.5, 0.7, 0.9], [0.5, 0.7, 0.9])
    assert (out["p"], out["wins"], out["losses"], out["a12"]) == (1.0, 0, 0, 0.5)


def test_compare_a_clear_improvement():
    b = [0.1 * k for k in range(20)]
    a = [v + 0.05 * (k + 1) for k, v in enumerate(b)]
    out = compare(a, b)
    assert out["wins"] == 20 and out["losses"] == 0
    assert out["p"] == pytest.approx(2 / 2**20)  # exact two-sided p when every job improves
    assert out["mean_diff"] == pytest.approx(0.525)


def test_compare_needs_paired_samples():
    with pytest.raises(ValueError):
        compare([1, 2], [1])
