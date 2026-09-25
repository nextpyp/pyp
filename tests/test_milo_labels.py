from pyp.detect.joint import zero_based_milo_labels


def test_zero_based_milo_labels_shifts_eval_cluster_ids():
    assert zero_based_milo_labels("1,2,5") == "0,1,4"
    assert zero_based_milo_labels("1, 4, 10") == "0,3,9"
    assert zero_based_milo_labels("3") == "2"


def test_zero_based_milo_labels_drops_non_positive_ids():
    assert zero_based_milo_labels("") == ""
    assert zero_based_milo_labels(None) == ""
    assert zero_based_milo_labels("0,1") == "0"
    assert zero_based_milo_labels("a,2") == "1"
