from trueparse.backends.reading_order import constrain_detector_order


def region(name, bbox, order, label="text"):
    return {"name": name, "coordinate": bbox, "order": order, "label": label}


def test_heading_inversion_is_corrected_at_detector_boundary():
    source = [
        region("intro", [100, 100, 580, 300], 1),
        region("body", [148, 397, 591, 493], 2),
        region("later", [149, 510, 303, 532], 3, "paragraph_title"),
        region("heading", [110, 363, 198, 385], 4, "paragraph_title"),
        region("right", [699, 168, 1104, 311], 5),
    ]
    result = constrain_detector_order(source)
    assert [r["name"] for r in result] == ["intro", "heading", "body", "later", "right"]
    assert result[1]["predicted_order"] == 4
    assert result[1]["order"] == 2
    assert source[3]["order"] == 4


def test_cross_column_priority_is_not_replaced_by_global_y_sort():
    source = [region("left", [10, 300, 100, 350], 1), region("right", [200, 10, 300, 50], 2)]
    assert constrain_detector_order(source) == source


def test_overlap_images_and_tables_keep_model_priority():
    source = [
        region("table", [0, 20, 200, 100], 1, "table"),
        region("a", [0, 20, 100, 60], 2),
        region("b", [0, 30, 100, 70], 3),
        region("image", [0, 0, 200, 200], None, "image"),
    ]
    assert constrain_detector_order(source) == source


def test_three_columns_are_preserved_and_each_column_orders_independently():
    source = []
    for column in range(3):
        x = column * 200
        source.extend(
            [
                region(f"body{column}", [x, 50, x + 100, 90], column * 2 + 1),
                region(f"head{column}", [x, 10, x + 80, 30], column * 2 + 2, "paragraph_title"),
            ]
        )
    assert [r["name"] for r in constrain_detector_order(source)] == [
        "head0",
        "body0",
        "head1",
        "body1",
        "head2",
        "body2",
    ]
