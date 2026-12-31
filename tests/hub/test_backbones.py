# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from src.hub.backbones import VJEPA_BASE_URL


class TestHubBaseUrl(unittest.TestCase):
    """torch.hub entry points download checkpoints from VJEPA_BASE_URL.

    A committed dev override (e.g. http://localhost:8300, issue #174) silently
    breaks every ``pretrained=True`` entry point, so pin the public CDN here.
    """

    def test_base_url_points_to_public_cdn(self):
        self.assertEqual(VJEPA_BASE_URL, "https://dl.fbaipublicfiles.com/vjepa2")

    def test_base_url_is_not_a_local_dev_override(self):
        for local_host in ("localhost", "127.0.0.1", "0.0.0.0"):
            self.assertNotIn(local_host, VJEPA_BASE_URL)


if __name__ == "__main__":
    unittest.main()
