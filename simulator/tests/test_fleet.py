import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

LINUX = Path(__file__).parents[1] / "linux"
sys.path.insert(0, str(LINUX))
spec = importlib.util.spec_from_file_location("fleet", LINUX / "fleet.py")
fleet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fleet)


class Fleet(unittest.TestCase):
    def test_roles(self):
        for command, who in {
            r"C:\Games\R5C-S31\r5apex_dx12.local.exe -novid -userdir C:\Games\r5c-clients\logs\x-client2": "1 号",
            r"C:\Games\r5c-clients\client-12\r5apex_dx12.local.exe -novid": "12 号",
            r"C:\Games\R5C-S31\.r5c\server\r5apex_ds.exe -dedicated": "服务端",
            r"C:\users\x\Desktop\R5CLauncherRust (1).exe": "启动器",
            r"C:\windows\system32\explorer.exe /desktop=c1,1280x720 C:\users\x\Desktop\R5CLauncherRust (1).exe": None,
            "/opt/wine-stable/bin/wineserver": "wineserver",
        }.items():
            self.assertEqual(fleet.role(command), who, command)

    def test_fill_cache(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "a/b")
            folder.mkdir(parents=True)

            def put(number, size):
                for end in ("toc", "bin"):
                    Path(folder, f"{number:016x}.{end}").write_bytes(b"x" * size)

            put(0x100, 32), put(0x101, 1000), put(0x102, 900), put(0x103, 300)
            put(0xABC000, 50)  # 别的程序
            with mock.patch.object(fleet, "CACHE", Path(root)), mock.patch.object(fleet, "KEEP", 0):
                fleet.fill_cache(1)
            sizes = {p.stem[-3:]: p.stat().st_size for p in folder.glob("*.bin")}
            self.assertEqual(sizes, {"100": 1000, "101": 1000, "102": 900, **{f"{n:x}": 1000 for n in range(0x103, 0x108)}, "000": 50})
            self.assertFalse(list(folder.glob("*.new")))


if __name__ == "__main__":
    unittest.main()
