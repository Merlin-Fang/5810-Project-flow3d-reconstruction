"""Targeted launcher tests; no GPU kernels, models or training trajectories."""
import tempfile,unittest,os,subprocess,json
from pathlib import Path
from unittest.mock import patch
from experiments.cis5180_final.common import atomic,read,identity,alive
from experiments.cis5180_final.control import lock_gpu,DuplicateRunError
from experiments.cis5180_final.worker import record_validation,find_latest

class FinalControl(unittest.TestCase):
    def test_identity_rejects_reused_PID(self):
        r=identity(os.getpid());self.assertTrue(alive(r));self.assertFalse(alive(dict(r,start_ticks='invalid')))
    def test_atomic_json_and_replace(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.json';atomic(p,{'a':1});atomic(p,{'a':2});self.assertEqual(read(p),{'a':2})
    def test_checkpoint_receipt_arrays_and_scalars_are_serializable(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'best.json';receipt=dict(training_key=np.array([4294967295,123],dtype=np.uint32),updates=np.int64(10000))
            atomic(p,dict(checkpoint=receipt,validation=dict(mean_CD_L1=np.float32(.01))))
            result=read(p);self.assertEqual(result['checkpoint']['training_key'],[4294967295,123]);self.assertEqual(result['checkpoint']['updates'],10000)
            with self.assertRaises(ValueError):atomic(p,dict(value=np.float32(float('nan'))))
            self.assertEqual(read(p),result)
    def test_first_validation_best_write_with_real_receipt_shape(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);v=run/'validation/update_00010000_seed_2026';v.mkdir(parents=True)
            summary=dict(updates=10000,n_objects=100,mean_CD_L1=.01);atomic(v/'summary.json',summary)
            record_validation(run,summary,dict(path='cp10000',updates=10000,training_key=np.array([13,42],dtype=np.uint32)))
            self.assertEqual(read(run/'best.json')['checkpoint']['training_key'],[13,42])
    def test_cross_process_lock_exclusion(self):
        # Distinct dummy GPU number, never the real job locks.
        f=lock_gpu(987654)
        try:
            with self.assertRaises(DuplicateRunError):lock_gpu(987654)
        finally:f.close()
    def test_best_selection_never_uses_latest_or_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);v=run/'validation';v.mkdir()
            for step,score in [(7500,.03),(15000,.02),(20000,.025)]:
                p=v/f'update_{step:08d}_seed_2026';p.mkdir();summary=dict(updates=step,mean_CD_L1=score)
                atomic(p/'summary.json',summary);record_validation(run,summary,dict(path=f'cp{step}',updates=step))
            self.assertEqual(read(run/'best.json')['checkpoint']['updates'],15000)
            self.assertEqual(read(run/'last_validation.json')['trend']['classification'],'deteriorating')
    def test_incomplete_checkpoint_excluded_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            for step,complete in [(1000,True),(2000,False)]:
                p=run/'checkpoints'/f'update_{step:08d}';(p/'state').mkdir(parents=True)
                if complete:atomic(p/'receipt.json',dict(updates=step,path=str(p)));(p/'state/_CHECKPOINT_METADATA').write_text('{}')
            self.assertEqual(find_latest(run)['updates'],1000)

if __name__=='__main__':unittest.main()
