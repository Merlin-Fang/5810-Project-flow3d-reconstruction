"""Fresh16K preparation CLI; see experiments/cis5180_16k/README.md."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.cis5180_16k.integrity import verify_sources
verify_sources()
from experiments.cis5180_16k.driver import main
if __name__=='__main__':main()
