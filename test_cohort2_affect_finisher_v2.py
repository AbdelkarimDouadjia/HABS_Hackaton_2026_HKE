import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import finish_cohort2_affect_v2 as m


class ReportMetadataRepairChecks(unittest.TestCase):
    def test_parent_metadata_derived_only_from_existing_frozen_binding(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2finish_metadata_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            path=directory/'study_plan.json';path.write_text('{"synthetic":"parent"}')
            config={'source_hashes':{str(path.relative_to(m.ROOT)):m.sha(path)}}
            self.assertNotIn('required_parent_control',config)
            with patch.object(m.run.parent,'OUT',directory):
                self.assertEqual(m.parent_plan_sha(config),m.sha(path))
                path.write_text('{"synthetic":"changed"}')
                with self.assertRaises(AssertionError):m.parent_plan_sha(config)

    def test_unbound_parent_plan_is_rejected(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2finish_unbound_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            (directory/'study_plan.json').write_text('{"synthetic":"unbound"}')
            with patch.object(m.run.parent,'OUT',directory):
                with self.assertRaises(KeyError):m.parent_plan_sha({'source_hashes':{}})


if __name__=='__main__':unittest.main()
