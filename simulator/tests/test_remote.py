import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "linux"))
from remote import HEAD, Pipe, fill_key  # noqa: E402


class RemoteTest(unittest.TestCase):
    def test_key_is_filled_on_the_server_side(self):
        self.assertEqual(fill_key(b"AUTH none\nEVAL", b"k"), b"AUTH k\nEVAL")
        with self.assertRaises(ValueError):
            fill_key(b"EVAL x\n", b"k")

    def test_frames_survive_the_pipe(self):
        data = HEAD.pack(b"u", 3, 2) + b"ab" + HEAD.pack(b"x", 3, 0)
        pipe = Pipe(io.BytesIO(data), io.BytesIO())
        self.assertEqual([pipe.read(), pipe.read(), pipe.read()], [(b"u", 3, b"ab"), (b"x", 3, b""), None])


if __name__ == "__main__":
    unittest.main()
