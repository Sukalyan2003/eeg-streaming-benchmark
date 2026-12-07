"""EDF structural gates use tiny generated files, independent of private data."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from validate_revision_data import header,eeg_picks,normalize_label


def fixture(path,records=2,dummy=False,bad_eeg=False):
    labels=["EEG Fp1"]+(["-"] if dummy else [])
    n=len(labels)
    def field(v,width):return str(v).encode().ljust(width,b" ")
    main=(field(0,8)+field("X",80)+field("X",80)+field("01.01.00",8)+field("00.00.00",8)
          +field(256*(n+1),8)+field("",44)+field(records,8)+field(1,8)+field(n,4))
    parts=[]
    for values,width in [(labels,16),([""]*n,80),(["uV"]*n,8),([-100]*n,8),([100]*n,8),
                         ([-32768]+([0] if dummy else []),8),
                         ([0 if bad_eeg else 32767]+([0] if dummy else []),8),
                         ([""]*n,80),([256]*n,8),([""]*n,32)]:
        parts.append(b"".join(field(v,width) for v in values))
    path.write_bytes(main+b"".join(parts)+b"\0"*(max(0,records)*n*256*2))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/"test.edf"
    def tearDown(self):self.tmp.cleanup()
    def test_empty_recording_is_rejected(self):
        fixture(self.path,records=0)
        with self.assertRaisesRegex(ValueError,"empty"):header(self.path)
    def test_partial_payload_is_rejected(self):
        fixture(self.path);self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"payload"):header(self.path)
    def test_dummy_calibration_is_ignored_but_not_selected(self):
        fixture(self.path,dummy=True)
        h=header(self.path)
        self.assertEqual(h["ignored_dummy_calibration_channels"],1)
        self.assertEqual(eeg_picks(h["labels"],"bdsp",[{"name":"Fp1","type":"EEG","status":"good"}]),[0])
    def test_unusable_eeg_calibration_is_rejected(self):
        fixture(self.path,bad_eeg=True)
        # Set physical limits equal for the EEG channel.
        data=bytearray(self.path.read_bytes());data[256+112:256+120]=b"-100    ";self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError,"calibration"):header(self.path)
    def test_prefix_normalization_preserves_electrode_identity(self):
        self.assertEqual(normalize_label("EEG Fp2"),"Fp2")
        self.assertEqual(normalize_label("EEG Fp1-F7"),"Fp1-F7")


if __name__=="__main__":unittest.main()
