"""多开程序中不依赖 Windows 和游戏的部分。运行：python -m unittest discover -s tests"""

import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import second_client as sc  # noqa: E402

CHECK = b"\xb9" + struct.pack("<I", 37131) + b"\x66\x3b\xc1"
TEXTS = b"connect 127.0.0.1:37131\n\0" + b"xx\0" + b"127.0.0.1:37131\0"


class PatchTest(unittest.TestCase):
    def test_replaces_every_site(self):
        image = b"\x90".join([CHECK] * 4) + TEXTS
        out = bytearray(image)
        for at, data in sc.patch_image(image, 37131, 37141):
            out[at : at + len(data)] = data
        self.assertEqual(out.count(struct.pack("<I", 37141)), 4)
        self.assertNotIn(b"37131", out)
        self.assertEqual(out.count(b"127.0.0.1:37141"), 2)

    def test_rejects_unknown_build(self):
        with self.assertRaises(RuntimeError):
            sc.patch_image(CHECK * 3 + TEXTS, 37131, 37141)
        with self.assertRaises(RuntimeError):
            sc.patch_image(CHECK * 4, 37131, 37141)


class RelayTest(unittest.TestCase):
    def test_port_is_remapped(self):
        sc.PortSocket.port = 37141
        module = sc.SocketModule()
        with module.socket(module.AF_INET, module.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 37131))
            self.assertEqual(s.getsockname(), ("127.0.0.1", 37141))
        with module.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            self.assertNotEqual(s.getsockname()[1], 37141)

    def test_scripts_only_see_own_player(self):
        code = "entity p=GetPlayerArray()[0];"
        out = sc.own_player(code, "P2")
        self.assertTrue(out.endswith("entity p=r5cOwn[0];"))
        self.assertIn('=="P2"', out)
        self.assertEqual(sc.own_player("Time()", "P2"), "Time()")

    def test_slots_do_not_collide(self):
        slots = [sc.Slot("/g", "/w", n) for n in range(2, 10)]
        for field in ("port", "uid", "tree", "state"):
            self.assertEqual(len({getattr(s, field) for s in slots}), 8)
        self.assertNotIn(37132, [s.port for s in slots])

class ProfileTest(unittest.TestCase):
    def test_inherits_without_touching_main_player(self):
        class Layout:
            SAVE_DIRNAME, PREFS_DIRNAME = "saves", "playerprefs"
            EQUIPMENT_FILENAME = "equipment.dat"

            @staticmethod
            def saves_path(profile, uid):
                return profile / "saves/accounts" / str(uid)

        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "main"), Path(folder, "extra")
            account = source / "saves/accounts/7"
            files = {
                source / "local/settings.cfg": b"s",
                account / "equipment.dat": b"e",
                account / f"playerprefs/{sc.BASE_UID}/fr_settings.dat": b"main",
                account / "playerprefs/9900000033/fr_settings.dat": b"old",
            }
            for path, data in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            sc.inherit_profile(Layout, source, target, 9900000033)
            files[account / "playerprefs/9900000033/fr_settings.dat"] = b"main"
            files[target / "local/settings.cfg"] = b"s"
            files[target / "saves/accounts/9900000033/equipment.dat"] = b"e"
            found = {p: p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}
            self.assertEqual(found, files)
            with self.assertRaises(ValueError):
                sc.inherit_profile(Layout, source, target, sc.BASE_UID)


if __name__ == "__main__":
    unittest.main()
