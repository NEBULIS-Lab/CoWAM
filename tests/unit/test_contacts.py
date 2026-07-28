from cowam.coordination import ContactBaseline, ContactDeltaDetector


def _contact(left: str, right: str, impulse: float):
    return {"body_a": left, "body_b": right, "impulse_l2_sum": impulse}


def test_contact_detector_ignores_resting_and_wheel_contacts() -> None:
    baseline = ContactBaseline.from_contacts(
        [_contact("fl_link2", "fl_base", 0.2), _contact("wheel", "ground", 10.0)]
    )
    detector = ContactDeltaDetector(baseline)

    deltas = detector.detect(
        [_contact("fl_link2", "fl_base", 0.2), _contact("wheel", "obstacle", 2.0)]
    )

    assert deltas == ()


def test_contact_detector_reports_novel_and_sharply_increased_contacts() -> None:
    baseline = ContactBaseline.from_contacts([_contact("left_link", "table", 0.1)])
    detector = ContactDeltaDetector(baseline)

    deltas = detector.detect(
        [
            _contact("left_link", "table", 0.6),
            _contact("left_link", "right_link", 0.8),
        ]
    )

    assert [(delta.pair, delta.reason) for delta in deltas] == [
        (("left_link", "right_link"), "novel_pair"),
        (("left_link", "table"), "baseline_impulse_increase"),
    ]
