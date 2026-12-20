"""Offline integrity checks for the supervisor and local backup."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from contextlib import contextmanager
from uuid import uuid4
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.run_queue import validate, write
from scripts.sync_archive import pull
from scripts.verify_archive import verify


@contextmanager
def workspace():
    path = Path("tests") / ("test-output-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def packed(name, data):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        header = tarfile.TarInfo(name)
        header.size = len(data)
        archive.addfile(header, io.BytesIO(data))
    return buffer.getvalue()


class ArchiveTests(unittest.TestCase):
    def test_early_divergence_is_a_result(self):
        t = dict(id="test", config=dict(num_rounds=100))
        r = dict(config=t["config"], run_meta=dict(code_sha256="abc"),
                 summary=dict(diverged=True, diverged_round=1),
                 history=[dict(diverged=True, round=1)])
        self.assertEqual(validate(r,t,"abc"), "diverged")
        with self.assertRaises(ValueError):
            validate(r,t,"wrong")
        r["summary"]["diverged"] = False
        with self.assertRaises(ValueError):
            validate(r,t,"abc")

    def test_strict_pull(self):
        with workspace() as tmp:
            args = SimpleNamespace(root=Path(tmp), python="python")
            data = b'{"test":123}'
            name, hashes = "raw_results/abc.json", {"abc":hashlib.sha256(data).hexdigest()}
            with patch("scripts.sync_archive.ssh",return_value=packed(name, data)):
                pull(args,[name],hashes)
            self.assertEqual((args.root/name).read_bytes(), data)
            for member, body in ((name,b"corrupted"),("../unrequested.json",data)):
                with patch("scripts.sync_archive.ssh",return_value=packed(member,body)):
                    with self.assertRaises(ValueError):
                        pull(args,[name],hashes)
                self.assertEqual((args.root/name).read_bytes(),data)

    def test_staging_and_completeness(self):
        with workspace() as tmp:
            root = Path(tmp)
            write(root/"manifest.json",dict(n_tasks=1,tasks=[{"id":"abc"}]))
            write(root/"environment.json",dict(data={}))
            write(root/"checksums.json",{})
            with self.assertRaises(ValueError):
                write(root/"checksums.json",{"nan":float("nan")})
            self.assertEqual(json.loads((root/"checksums.json").read_bytes()), {})
            self.assertEqual(verify(root)["missing"],1)
            with self.assertRaises(ValueError):
                verify(root,require_complete=True)


if __name__ == "__main__":
    unittest.main()
