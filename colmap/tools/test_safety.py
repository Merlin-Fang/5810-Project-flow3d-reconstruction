"""Small execution tests for process isolation and safety boundaries; no GPU work."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import psutil

import bounded


class SafetyTests(unittest.TestCase):
    def test_affinity_and_setup_address_limit(self):
        with tempfile.TemporaryDirectory(prefix='colmap-test-') as tmp:
            out=Path(tmp)/'run'
            bounded.run([sys.executable,'-c',
                'import os,resource; assert len(os.sched_getaffinity(0))==2; '
                'assert resource.getrlimit(resource.RLIMIT_AS)[0]==8*1024**3; '
                'assert os.environ["OPENBLAS_NUM_THREADS"]=="2"'],
                out,seconds=10,address_limit=True)
            with self.assertRaises(FileExistsError):
                bounded.run(['/usr/bin/true'],out,seconds=10)

    def test_deadline(self):
        with tempfile.TemporaryDirectory(prefix='colmap-test-') as tmp:
            out=Path(tmp)/'run'
            with self.assertRaises(RuntimeError):
                bounded.run([sys.executable,'-c','import time; time.sleep(10)'],out,seconds=1)
            receipt=json.loads((out/'usage.json').read_text())
            self.assertLess(receipt['runtime_seconds'],4)
            self.assertNotEqual(receipt['returncode'],0)

    def test_rss_watchdog_leaves_unrelated_process_alive(self):
        outsider=subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)'])
        try:
            with tempfile.TemporaryDirectory(prefix='colmap-test-') as tmp:
                out=Path(tmp)/'run'
                # Shrink the budget rather than allocating 8 GiB for a test.
                with patch.object(bounded,'GIB',1024), self.assertRaises(RuntimeError):
                    bounded.run([sys.executable,'-c','import time; time.sleep(10)'],out,seconds=5)
                receipt=json.loads((out/'usage.json').read_text())
                self.assertEqual(receipt['stop_reason'],'Host RSS target exceeded')
                self.assertIsNone(outsider.poll())
        finally:
            outsider.terminate();outsider.wait(timeout=5)

    def test_occupied_gpu_refuses_to_launch(self):
        with tempfile.TemporaryDirectory(prefix='colmap-test-') as tmp:
            with patch.object(bounded.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'0, 0\n','')):
                with patch.object(bounded,'gpu_snapshot',return_value=[(123,20)]):
                    with patch.object(bounded.subprocess,'Popen') as popen:
                        with self.assertRaisesRegex(RuntimeError,'compute processes'):
                            bounded.run(['/usr/bin/true'],Path(tmp)/'run',gpu='test',seconds=5)
                        popen.assert_not_called()

    def test_watchdog_also_stops_descendant_ignoring_term(self):
        with tempfile.TemporaryDirectory(prefix='colmap-test-') as tmp:
            marker=Path(tmp)/'child.pid';out=Path(tmp)/'run'
            child_code='import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)'
            parent_code=(
                'import subprocess,sys,time,pathlib; '
                'p=subprocess.Popen([sys.executable,"-c",sys.argv[2]]); '
                'pathlib.Path(sys.argv[1]).write_text(str(p.pid)); '
                'time.sleep(.2); allocation=bytearray(50*1024**2); time.sleep(30)')
            with patch.object(bounded,'GIB',5*1024**2), self.assertRaises(RuntimeError):
                bounded.run([sys.executable,'-c',parent_code,str(marker),child_code],out,seconds=5)
            self.assertTrue(marker.exists())
            pid=int(marker.read_text())
            deadline=time.monotonic()+2
            while True:
                try:
                    status=psutil.Process(pid).status()
                    if status==psutil.STATUS_ZOMBIE:
                        break
                except psutil.NoSuchProcess:
                    break
                if time.monotonic()>=deadline:
                    self.fail('Descendant survived watchdog process-group cleanup')
                time.sleep(.01)


if __name__=='__main__':
    unittest.main()
