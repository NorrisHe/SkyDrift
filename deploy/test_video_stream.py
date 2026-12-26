"""Check prefix reuse without starting a model or opening a socket."""

import sys
import unittest
from unittest.mock import Mock, patch

import video_stream as video


class VideoTests(unittest.TestCase):
    def test_prefix_and_recovery(self):
        av = Mock()
        codec = av.CodecContext.create.return_value
        frame = Mock(width=640, height=384)
        frame.to_ndarray.return_value.shape = (384, 640, 3)
        codec.decode.return_value = [frame]
        with patch.dict(sys.modules, {"av": av}):
            decoder = video._StreamDecoder()
            decoder.decode(["YQ==", "Yg=="])
            decoder.decode(["YQ==", "Yg==", "Yw=="])
            self.assertEqual(codec.decode.call_count, 3)
            decoder.decode(["YQ==", "ZA=="])
            self.assertEqual(av.CodecContext.create.call_count, 2)
            with self.assertRaises(ValueError):
                decoder.decode(["YQ==", "ZA==", "!!!!"])
            self.assertIsNone(decoder.codec)
            self.assertFalse(decoder.hashes)
            self.assertFalse(decoder.frames)
