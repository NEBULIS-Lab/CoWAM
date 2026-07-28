from __future__ import annotations

import numpy as np

from scripts.visualization.export_video_filmstrip import compose_filmstrip


def test_compose_filmstrip_has_stable_grid_dimensions() -> None:
    baseline = [np.full((24, 32, 3), index * 20, dtype=np.uint8) for index in range(3)]
    learned = [np.full((24, 32, 3), 255 - index * 20, dtype=np.uint8) for index in range(3)]

    image = compose_filmstrip(
        [
            ("baseline", baseline, [0, 5, 10]),
            ("learned", learned, [0, 5, 10]),
        ],
        frame_width=64,
        label_width=80,
        header_height=20,
    )

    assert image.size == (272, 136)
    assert np.asarray(image).std() > 0
