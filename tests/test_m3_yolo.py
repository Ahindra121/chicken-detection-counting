import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ultralytics.data.augment import Albumentations

from pipeline import m3_yolo


class TestM3Yolo(unittest.TestCase):
    def test_albumentations_fallback_is_a_no_op(self):
        with (
            patch.dict(sys.modules, {'albumentations': None}),
            patch.object(Albumentations, '__init__', Albumentations.__init__),
            patch.object(Albumentations, '_m3_disabled', False, create=True),
        ):
            m3_yolo._tat_albumentations_ngam_dinh({})
            flip_idx = [1, 0]
            transform = Albumentations(p=0.75, transforms=[], flip_idx=flip_idx, future_option=True)

            self.assertEqual(transform.p, 0.75)
            self.assertEqual(transform.flip_idx, flip_idx)
            self.assertIsNone(transform.transform)
            self.assertIs(transform.contains_spatial, False)
            self.assertEqual(transform.topology_transforms, [])
            img = object()
            labels = {'img': img, 'cls': [0]}
            self.assertIs(transform(labels), labels)
            self.assertEqual(labels, {'img': img, 'cls': [0]})

    def test_backup_callback_copies_files_from_trainer_save_dir(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_dir = root / 'actual-run'
            weights = save_dir / 'weights'
            weights.mkdir(parents=True)
            files = {
                weights / 'last.pt': b'last checkpoint',
                weights / 'best.pt': b'best checkpoint',
                save_dir / 'results.csv': b'epoch,metric\n1,0.8\n',
            }
            for path, contents in files.items():
                path.write_bytes(contents)

            model = Mock()
            backup_dir = root / 'backup'
            m3_yolo._gan_backup_callback(model, root / 'planned-run', backup_dir)
            model.add_callback.assert_called_once()
            event, callback = model.add_callback.call_args.args
            self.assertEqual(event, 'on_fit_epoch_end')
            callback(SimpleNamespace(save_dir=save_dir))

            for path, contents in files.items():
                with self.subTest(file=path.name):
                    self.assertEqual((backup_dir / path.name).read_bytes(), contents)


class TestBestEpoch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.weights = self.run_dir / 'weights'
        self.weights.mkdir()
        (self.run_dir / 'results.csv').write_text(
            'epoch,metrics/mAP50-95(B),metrics/mAP50(B)\n'
            '0,0.4,0.9\n'
            '1,0.6,0.8\n',
            encoding='utf-8',
        )

    def test_selects_zero_based_checkpoint_for_highest_map(self):
        checkpoint = self.weights / 'epoch1.pt'
        checkpoint.touch()
        (self.weights / 'epoch2.pt').touch()

        self.assertEqual(
            m3_yolo._chon_epoch_tot_nhat(self.run_dir),
            (2, 0.6, 0.8, str(checkpoint)),
        )

    def test_falls_back_to_best_checkpoint_when_epoch_checkpoint_is_missing(self):
        checkpoint = self.weights / 'best.pt'
        checkpoint.touch()

        self.assertEqual(
            m3_yolo._chon_epoch_tot_nhat(self.run_dir),
            (2, 0.6, 0.8, str(checkpoint)),
        )
