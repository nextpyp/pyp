from pyp.detect.joint import milo_classes_to_labels, zero_based_milo_labels


def test_zero_based_milo_labels_shifts_eval_cluster_ids():
    assert zero_based_milo_labels("1,2,5") == "0,1,4"
    assert zero_based_milo_labels("1, 4, 10") == "0,3,9"
    assert zero_based_milo_labels("3") == "2"


def test_zero_based_milo_labels_drops_non_positive_ids():
    assert zero_based_milo_labels("") == ""
    assert zero_based_milo_labels(None) == ""
    assert zero_based_milo_labels("0,1") == "0"
    assert zero_based_milo_labels("a,2") == "1"


def test_milo_classes_to_labels_selects_the_shown_clusters():
    # eval page "Cluster 1" + "Cluster 3" are ids 2,4 and parquet labels 1,3
    assert milo_classes_to_labels("2,4", 30) == "1,3"
    # the last cluster (id 30, "Cluster 29") is kept
    assert milo_classes_to_labels("30", 30) == "29"
    # numeric order, no duplicates, nothing at or above num_clusters
    assert milo_classes_to_labels("11,2,4,2", 30) == "1,3,10"
    assert milo_classes_to_labels("31", 30) == ""
    assert milo_classes_to_labels("", 30) == ""
    assert milo_classes_to_labels(None, 30) == ""
    # hand-written separators other than commas
    assert milo_classes_to_labels("2 4", 30) == "1,3"
    assert milo_classes_to_labels("2;4", 30) == "1,3"
    # id 0 has no label
    assert milo_classes_to_labels("0,2", 30) == "1"
