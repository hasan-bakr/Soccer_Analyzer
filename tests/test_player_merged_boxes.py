from soccer_analyzer.player_tracking.merged_boxes import remove_merged_boxes


def test_merged_box_and_stereo_support():
    merged = {"box": [621, 247.75, 695, 367.25], "score": .719}
    left = {"box": [621, 249.5, 667, 357.5], "score": .241}
    right = {"box": [651, 250, 697, 366], "score": .420}
    detections = [merged, left, right]
    assert remove_merged_boxes(detections) == [left, right]

    def metres(pixel):
        return tuple(value / 50 for value in pixel)

    assert remove_merged_boxes(detections, project=metres, other_ground=[(13, 7), (13.5, 7)]) == [left, right]
    assert remove_merged_boxes(detections, project=metres, other_ground=[(13, 7), (20, 20)]) == detections
    assert remove_merged_boxes([merged, left]) == [merged, left]
