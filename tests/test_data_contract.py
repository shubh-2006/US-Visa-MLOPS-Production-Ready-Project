import tempfile
import unittest
from pathlib import Path

import pandas as pd

from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_validation import DataValidation
from us_visa.entity.config_entity import DataIngestionConfig, DataValidationConfig
from us_visa.utils.dataset_contract import (
    canonical_fingerprint, check_frame, make_manifest, read_json, read_schema,
    split_from_manifest, write_json
)


def fixture():
    return pd.DataFrame([
        {
            "case_id": f"id{i}", "continent": "Asia", "education_of_employee": "Bachelor's",
            "has_job_experience": "Y", "requires_job_training": "N",
            "no_of_employees": -1 if i == 0 else i + 10, "yr_of_estab": 2000,
            "region_of_employment": "West", "prevailing_wage": 40000.25 + i,
            "unit_of_wage": "Year", "full_time_position": "Y",
            "case_status": "Certified" if i % 3 else "Denied",
        }
        for i in range(30)
    ])


class TestDataContract(unittest.TestCase):
    def setUp(self):
        self.schema = read_schema()
        self.frame = fixture()
        self.manifest = make_manifest(self.frame, self.schema, "test-fixture")

    def test_invalid_employees_warning(self):
        errors, warnings = check_frame(self.frame, self.schema)
        self.assertEqual(errors, [])
        self.assertTrue(any("non-positive" in warning for warning in warnings))

    def test_bad_schema_rejected(self):
        frame = self.frame.drop(columns="prevailing_wage")
        errors, _ = check_frame(frame, self.schema)
        self.assertTrue(errors)

    def test_missing_id_rejected_by_ingestion(self):
        frame = self.frame.drop(columns="case_id")
        with self.assertRaisesRegex(ValueError, "Column mismatch"):
            split_from_manifest(frame, self.schema, self.manifest)

    def test_invalid_label_rejected(self):
        frame = self.frame.copy()
        frame.loc[0, "case_status"] = "Unknown"
        errors, _ = check_frame(frame, self.schema)
        self.assertTrue(errors)

    def test_order_independent_fingerprint(self):
        shuffled = self.frame.sample(frac=1, random_state=99)
        self.assertEqual(canonical_fingerprint(shuffled, self.schema), self.manifest["canonical_sha256"])
        splits, _ = split_from_manifest(shuffled, self.schema, self.manifest)
        for name, split in splits.items():
            self.assertEqual(split["case_id"].tolist(), self.manifest["splits"][name])

    def test_changed_snapshot_rejected(self):
        frame = self.frame.copy()
        frame.loc[0, "prevailing_wage"] += 1
        with self.assertRaisesRegex(ValueError, "contents differ"):
            split_from_manifest(frame, self.schema, self.manifest)

    def test_overlap_rejected(self):
        manifest = make_manifest(self.frame, self.schema, "test-fixture")
        manifest["splits"]["test"][0] = manifest["splits"]["train"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            split_from_manifest(self.frame, self.schema, manifest)

    def test_full_csv_flow_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "fixture.csv"
            manifest_path = root / "manifest.json"
            self.frame.to_csv(csv_path, index=False)
            write_json(manifest_path, self.manifest)
            ing = DataIngestion(DataIngestionConfig(
                data_ingestion_dir=str(root / "ingestion"),
                source="csv",
                csv_file_path=str(csv_path),
                split_manifest_path=str(manifest_path),
            )).initiate_data_ingestion()
            config = DataValidationConfig(data_validation_dir=str(root / "validation"))
            val = DataValidation(ing, config).initiate_data_validation()
            self.assertTrue(val.validation_status)
            report = read_json(val.quality_report_file_path)
            self.assertEqual(report["drift"]["status"], "not_evaluated")
            # Simulate corruption between the two stages.
            frame = pd.read_csv(ing.validation_file_path)
            frame.loc[0, "prevailing_wage"] += 1
            frame.to_csv(ing.validation_file_path, index=False)
            val = DataValidation(ing, config).initiate_data_validation()
            self.assertFalse(val.validation_status)


if __name__ == "__main__":
    unittest.main()
