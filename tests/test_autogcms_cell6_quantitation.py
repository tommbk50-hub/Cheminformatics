import ast
import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


EXPORT = Path(__file__).resolve().parents[1] / "another_copy_of_autogcmsanalysis_(4) (3).py"
SOURCE = EXPORT.read_text(encoding="utf-8")
CELL = ast.parse(SOURCE.split("#@title 6.", 1)[1].split("\n", 1)[1].split("#@title 7.", 1)[0])
FUNCTIONS = {
    "_parsed_quant_species_json", "_resolve_quant_species", "_write_species_rrfs",
    "_purity_verified", "calibrate_rrf_from_standard_mzml", "update_quantitation_settings",
    "calculate_crude_reaction_conversion_summary", "_extract_agnostic_qc_metrics",
}
PURE = {"purity_verdict": "SPECTRA HOMOGENEOUS (PURE PEAK)", "coeluting_alerts": []}


class Rows(list):
    @property
    def columns(self):
        return self[0].keys() if self else ()

    def iterrows(self):
        return enumerate(self)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)


def optional_float(value):
    try:
        return float(value)
    except ValueError:
        return None


class QuantitationToolsTest(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "CC": {"name": "Internal standard", "role": "Internal Standard", "stoich": 1.0},
            "CCBr": {"name": "Brominated product", "role": "Product", "stoich": 1.0},
        }
        self.row = SimpleNamespace(children=[
            SimpleNamespace(value=x) for x in (1, "Brominated product", "Product", "CCBr", 108.0, "", 1.0, None)
        ])
        self.config = {
            "enabled": True, "rrf_basis": "weight", "area_source": "tic",
            "species_quant": {}, "estimate_uncal_at_1": True,
        }
        self.ns = {
            "json": json, "math": math, "contextlib": contextlib,
            "pd": SimpleNamespace(DataFrame=Rows, to_numeric=lambda x, **_: float(x)),
            "Chem": SimpleNamespace(MolFromSmiles=lambda s: s),
            "Descriptors": SimpleNamespace(MolWt={"CC": 30.07, "CCBr": 108.966}.__getitem__),
            "_canonical_smiles_safe": lambda s: s,
            "_assigned_peak_smiles": lambda a: a.get("smiles", ""),
            "_parse_optional_float": optional_float,
            "get_quant_metadata_from_table": lambda: self.meta,
            "table_container": SimpleNamespace(children=[None, self.row]),
            "QUANT_CONFIG": self.config,
            "_STANDARD_RRF_PROVENANCE": {},
            "extract_role_label": lambda a: a["role"],
            "apply_is_quantitation_to_detected_df": Mock(),
            "_refresh_detected_table_output": Mock(),
            "_trigger_workbench_refresh": Mock(),
            "check_peak_purity_and_coelution": Mock(return_value=PURE),
        }
        module = ast.Module(
            body=[node for node in CELL.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS],
            type_ignores=[],
        )
        exec(compile(module, str(EXPORT), "exec"), self.ns)

    def test_summary_keeps_area_conversion_and_separates_estimated_balance(self):
        peak_data = [
            ("Internal Standard", "CC", 50, "N/A"),
            ("Product", "CCBr", 20, "60.0%"),
            ("Reactant", "CCO", 10, "15.0%"),
            ("Reactant", "CO", 10, "45.0%"),
            ("Byproduct", "COC", 5, "5.0%"),
            ("Byproduct", "CCC", 5, "10.0% (est)"),
        ]
        self.ns["peak_assignments"] = {
            pid: {"smiles": smi, "role": role} for pid, (role, smi, _, _) in enumerate(peak_data, 1)
        }
        # Keep legacy qualitative role inference without excluding a real
        # table-configured byproduct from the quantitative balance.
        self.ns["extract_role_label"] = lambda a: "Ligand" if a["smiles"] == "COC" else a["role"]
        self.ns["detected_df"] = Rows([
            {"peak_id": pid, "retention_time": pid * 10.0, "normalised area": f"{area}%", "Assay Yield (%)": value}
            for pid, (_, _, area, value) in enumerate(peak_data, 1)
        ])
        self.ns["apply_is_quantitation_to_detected_df"].return_value = {
            "is_detected": True, "is_peak_id": 1, "lr_smiles": "CCO", "q_is_equiv": 0.2,
        }
        summary = self.ns["calculate_crude_reaction_conversion_summary"]()
        self.assertEqual(summary["estimated_sm_conversion_pct"], 55.56)
        assay = summary["quantitative_is_assay"]
        self.assertEqual(assay["remaining_lr_assay_pct"], 15)
        self.assertEqual(assay["true_sm_conversion_pct"], 85)
        self.assertEqual(assay["calibrated_mass_balance_pct"], 80)
        self.assertEqual(assay["total_est_mass_balance_pct"], 90)
        self.assertEqual(assay["unaccounted_mass_pct"], 10)
        self.assertTrue(assay["is_peak_pure"])

    def test_missing_and_disabled_leave_qualitative_summary_available(self):
        self.ns["detected_df"] = Rows()
        self.ns["apply_is_quantitation_to_detected_df"].return_value = {"is_detected": False}
        summarize = self.ns["calculate_crude_reaction_conversion_summary"]
        self.assertFalse(summarize()["quantitative_is_assay"]["is_detected"])
        self.config["enabled"] = False
        self.assertNotIn("quantitative_is_assay", summarize())

    def test_calibration_restores_live_state_on_success_and_failure(self):
        ns = self.ns
        ns.update(
            mzml_filename="crude.mzML", detected_df=Rows(), chrom=object(),
            prominence_input=SimpleNamespace(value=0.50), AGENT_MAX_SCALE_MULT=0.77,
            AGENT_EXTRA_SEEDS=[25.0], peak_assignments={}, display=Mock(), output_area=object(),
        )
        original = {key: ns[key] for key in (
            "mzml_filename", "detected_df", "chrom", "prominence_input",
            "AGENT_MAX_SCALE_MULT", "AGENT_EXTRA_SEEDS", "peak_assignments", "display", "output_area",
        )}

        def load(path):
            ns.update(mzml_filename=path, AGENT_EXTRA_SEEDS=[], AGENT_MAX_SCALE_MULT=0.85, default_prominence=0.08)
            ns["prominence_input"].value = 0.08

        def fit(prominence, **kwargs):
            self.assertEqual(kwargs, {"baseline_mode": "Auto", "detect_shoulders": True})
            self.assertEqual(prominence, 0.08)
            ns["detected_df"] = Rows([{"peak_id": 1, "area": 2}, {"peak_id": 2, "area": 8}])
            ns["peak_assignments"] = {
                pid: {"smiles": smi, "role": meta["role"]} for pid, (smi, meta) in enumerate(self.meta.items(), 1)
            }
            ns["chrom"] = object()
            return True

        ns["load_mzml_data"] = load
        ns["run_unified_pipeline"] = fit
        ns["_compute_deconvoluted_eic_areas"] = lambda: {1: 2, 2: 3}
        calibrate = ns["calibrate_rrf_from_standard_mzml"]
        result = calibrate("standard.mzML", 2, '{"brominated PRODUCT": 3}', "mg", "base_eic")
        self.assertAlmostEqual(result["calibrated"][0]["rrf_molar"], 108.966 / 30.07)
        self.assertAlmostEqual(result["calibrated"][0]["rrf_weight"], 1.0)
        self.assertAlmostEqual(float(self.row.children[5].value), 1.0)
        self.assertTrue(self.config["species_quant"]["CCBr"]["calibrated"])
        self.assertEqual(ns["_STANDARD_RRF_PROVENANCE"]["CCBr"]["area_source"], "base_eic")
        self.assertIn("will not contribute", result["warning"])
        for key, value in original.items():
            self.assertIs(ns[key], value)
        self.assertEqual(ns["prominence_input"].value, 0.50)
        self.assertNotIn("default_prominence", ns)
        ns["_trigger_workbench_refresh"].assert_called_once()

        ns["run_unified_pipeline"] = Mock(side_effect=RuntimeError("broken fit"))
        self.assertIn("broken fit", calibrate("broken.mzML", 1, '{"CCBr": 1}')["error"])
        for key, value in original.items():
            self.assertIs(ns[key], value)

    def test_qc_audits_even_small_standard_and_requires_evidence(self):
        self.ns.update(
            od=object(), NOISE_MAX_AREA_PCT=0.35, _estimate_method_time_scales=lambda df: (0.5, 4.0),
            _canonical_peak_name=lambda *_: "Spike", _get_active_tic_arrays=lambda: (None, None),
        )
        rows = Rows([{"peak_id": 1, "Role": "Internal Standard", "retention_time": 12, "scale": 2, "normalised area": "0.20%"}])
        self.ns["apply_is_quantitation_to_detected_df"].return_value = {"is_peak_id": 1}
        extract = self.ns["_extract_agnostic_qc_metrics"]
        result = extract(rows)
        self.ns["check_peak_purity_and_coelution"].assert_called_once_with(1)
        self.assertTrue(result["is_peak_found"])
        self.assertTrue(result["is_peak_pure"])
        self.ns["check_peak_purity_and_coelution"].return_value = {"error": "too few scans"}
        self.assertFalse(extract(rows)["is_peak_pure"])
        self.ns["check_peak_purity_and_coelution"].return_value = PURE
        self.ns["apply_is_quantitation_to_detected_df"].return_value = {"is_peak_id": None}
        self.assertFalse(extract(rows)["is_peak_found"])

    def test_auto_calibrated_rrf_converts_basis_but_does_not_cross_area_sources(self):
        cell5 = ast.parse(SOURCE.split("#@title 5.", 1)[1].split("\n", 1)[1].split("#@title 6.", 1)[0])
        metadata_fn = next(node for node in cell5.body if isinstance(node, ast.FunctionDef) and node.name == "get_quant_metadata_from_table")
        self.ns.update(_positive_quant_value=lambda x: (value if (value := optional_float(x)) and value > 0 else None),
                       INTERNAL_STANDARD_ROLE="Internal Standard")
        exec(compile(ast.Module(body=[metadata_fn], type_ignores=[]), str(EXPORT), "exec"), self.ns)
        self.ns["_STANDARD_RRF_PROVENANCE"]["CCBr"] = {
            "table_rrf": 1.0, "weight": 1.0, "molar": 3.0, "area_source": "tic",
        }
        self.row.children[5].value = "1"
        read = lambda: self.ns["get_quant_metadata_from_table"]()["CCBr"]
        self.assertEqual(read()["rrf"], 1.0)
        self.config["rrf_basis"] = "molar"
        self.assertEqual(read()["rrf"], 3.0)
        self.assertEqual(self.row.children[5].value, "3")
        self.config["area_source"] = "base_eic"
        self.assertIsNone(read()["rrf"])
        self.assertTrue(read()["invalid_rrf"])
        self.row.children[5].value = "2"
        self.assertEqual(read()["rrf"], 2.0)


if __name__ == "__main__":
    unittest.main()
