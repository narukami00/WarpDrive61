import tempfile
import unittest
from pathlib import Path
from projects import Project


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.root = self.dir / 'project'
        self.root.mkdir()
        (self.root / 'index.html').write_text('original', encoding='utf8')
        self.p = Project.create(self.dir / 'session', self.root)
        self.ids = ['a' * 16, 'b' * 16]
        self.p.save_checkpoint(self.ids[0])
        (self.p.draft / 'index.html').write_text('after first', encoding='utf8')
        (self.p.home / 'pi' / 'sessions').mkdir(parents=True)
        (self.p.home / 'pi' / 'sessions' / 'history').write_text('first response')
        self.p.save_checkpoint(self.ids[1])
        (self.p.draft / 'index.html').write_text('after second', encoding='utf8')
        self.p.meta['turns'] = [dict(id=tid, state='done', prompt=str(i)) for i, tid in enumerate(self.ids)]
        self.p.inspect()

    def test_branches_snapshot_without_modifying_original(self):
        branch = self.p.branch_after(self.dir / 'branch', 0)
        self.assertEqual((branch.draft / 'index.html').read_text(), 'after first')
        self.assertEqual((self.p.draft / 'index.html').read_text(), 'after second')
        self.assertEqual((self.root / 'index.html').read_text(), 'original')
        self.assertEqual(len(branch.meta['turns']), 1)
        self.assertEqual((branch.home / 'pi' / 'sessions' / 'history').read_text(), 'first response')
        (branch.draft / 'index.html').write_text('independent')
        self.assertEqual((self.p.draft / 'index.html').read_text(), 'after second')

    def test_unavailable_and_incomplete_refused_without_destination(self):
        dest = self.dir / 'branch'
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            self.p.branch_after(dest, 1)
        self.p.meta['turns'][0]['state'] = 'running'
        with self.assertRaisesRegex(ValueError, 'completed'):
            self.p.branch_after(dest, 0)
        self.assertFalse(dest.exists())

    def test_latest_saved_checkpoint_and_disk_conflict(self):
        post_id = 'c' * 16
        self.p.save_checkpoint(post_id)
        self.p.meta['turns'][1]['branchCheckpoint'] = post_id
        branch = self.p.branch_after(self.dir / 'latest', 1)
        self.assertEqual((branch.draft / 'index.html').read_text(), 'after second')
        self.assertIsNotNone(branch.branch_checkpoint(1))
        (self.root / 'index.html').write_text('external change', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'changed on disk'):
            branch.apply()
        with self.assertRaisesRegex(ValueError, 'changed on disk'):
            self.p.apply()
        self.assertEqual((self.root / 'index.html').read_text(), 'external change')

    def test_invalid_index_and_existing_destination_refused(self):
        with self.assertRaises(ValueError):
            self.p.branch_after(self.dir / 'branch', True)
        with self.assertRaises(ValueError):
            self.p.branch_after(self.root, 0)
        self.assertEqual((self.root / 'index.html').read_text(), 'original')


if __name__ == '__main__':
    unittest.main()
