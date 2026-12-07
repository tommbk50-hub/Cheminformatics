import ast
import contextlib
import importlib.util
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


EXPORT = Path(__file__).resolve().parents[1] / "another_copy_of_autogcmsanalysis_(4) (3).py"
FUNCTIONS = {
    "calculate_exact_mass", "create_table_row", "get_quant_metadata_from_table",
    "_canonical_smiles_safe", "_parse_optional_float", "_positive_quant_value",
    "_assigned_peak_smiles", "_resolve_lr_and_is_mmol", "_compute_deconvoluted_eic_areas",
    "apply_is_quantitation_to_detected_df", "_nnls_unmix_ms1_spectra", "run_reaction_prediction",
}
GLOBALS = {"QUANT_CONFIG", "INTERNAL_STANDARD_ROLE", "INPUT_ROLES", "ROLE_OPTIONS"}


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "rdkit", "scipy", "ipywidgets")),
    "requires the notebook's scientific stack",
)
class Cell5QuantitationTests(unittest.TestCase):
    def setUp(self):
        import ipywidgets as widgets
        import numpy as np
        import pandas as pd
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        from scipy.optimize import nnls

        source = EXPORT.read_text(encoding="utf-8").split("#@title 5. Headless", 1)[1]
        source = source.split("\n", 1)[1].split("#@title 6.", 1)[0]
        selected_nodes = [
            node for node in ast.parse(source).body
            if (isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS)
            or (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id in GLOBALS for target in node.targets))
        ]
        self.ns = {
            "np": np, "pd": pd, "Chem": Chem, "Descriptors": Descriptors, "widgets": widgets, "nnls": nnls,
            "scipy": SimpleNamespace(signal=SimpleNamespace(medfilt=lambda values, **_: values)),
            "chrom": None, "_mark_rxn_dirty": Mock(), "render_structure_gallery": Mock(),
        }
        exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(EXPORT), "exec"), self.ns)
        self.make_row = self.ns["create_table_row"]
        self.config = self.ns["QUANT_CONFIG"]
        self.apply = self.ns["apply_is_quantitation_to_detected_df"]
        self.meta = self.ns["get_quant_metadata_from_table"]
        self.rows = [
            ("Internal standard", "Internal Standard", "CC", None, 1.0),
            ("Limiting reactant", "Reactant", "CO", 1.0, 1.0),
            ("Other reactant", "Reactant", "CCO", 1.0, 1.0),
            ("Brominated product", "Product", "CCBr", 2.0, 2.0),
            ("Uncalibrated byproduct", "Byproduct", "CCC", None, 1.0),
            ("Uncalibrated product", "Product", "CCCC", None, 1.0),
        ]
        self.ns["header_row"] = widgets.HBox()
        self.ns["table_container"] = widgets.VBox(
            [self.ns["header_row"]] + [self.make_row(i, *entry) for i, entry in enumerate(self.rows, 1)]
        )
        self.ns["peak_assignments"] = {
            i: {"role": role, "mols": [Chem.MolFromSmiles(smi)]}
            for i, (_, role, smi, _, _) in enumerate(self.rows, 1)
        }
        self.df = self.ns["detected_df"] = pd.DataFrame({
            "peak_id": range(1, 7), "area": [100, 75, 300, 400, 50, 125],
        })

    def test_molar_assay_and_stoich_exclude_nonlimiting_reactant(self):
        self.config.update(enabled=True, limiting_reactant_smi="OC", estimate_uncal_at_1=True)
        result = self.apply()
        self.assertEqual((result["is_detected"], result["is_peak_id"], result["lr_smiles"]), (True, 1, "CO"))
        self.assertAlmostEqual(result["q_is_equiv"], 0.2)
        self.assertEqual(self.df["Assay Yield (%)"].tolist(),
                         ["N/A", "15.000000%", "N/A", "80.000000%", "10.000000%(est)", "N/A"])
        self.assertAlmostEqual(float(self.df.loc[3, "Calc. mmol"]), 0.4)
        product_cells = self.ns["table_container"].children[4].children
        product_cells[5].value = "4"
        product_cells[6].value = 1.0
        self.apply()
        self.assertEqual(self.df.loc[3, "Assay Yield (%)"], "20.000000%")
        self.assertEqual(self.config["species_quant"]["CCBr"]["rrf"], 4.0)

    def test_weight_basis_uses_average_molecular_weight_for_bromine(self):
        chem, descriptors = self.ns["Chem"], self.ns["Descriptors"]
        is_mol, lr_mol, product_mol = map(chem.MolFromSmiles, ("CC", "CO", "CCBr"))
        mw_is, mw_lr, mw_product = map(descriptors.MolWt, (is_mol, lr_mol, product_mol))
        self.config.update(enabled=True, limiting_reactant_smi="CO", rrf_basis="weight",
                           charge_unit="mg", lr_charge=2 * mw_lr, is_charge=0.25 * mw_is)
        result = self.apply()
        self.assertAlmostEqual(result["q_is_equiv"], 0.125)
        expected = 100 * 2 * (400 / 100) * 0.125 / (2 * mw_product / mw_is)
        mono = 100 * 2 * (400 / 100) * 0.125 / (
            2 * descriptors.ExactMolWt(product_mol) / descriptors.ExactMolWt(is_mol)
        )
        actual = float(self.df.loc[3, "Assay Yield (%)"].rstrip("%"))
        self.assertAlmostEqual(actual, expected, places=5)
        self.assertNotAlmostEqual(actual, mono, places=3)

    def test_missing_ambiguous_and_disabled_clear_previous_quantitation(self):
        self.config.update(enabled=True, limiting_reactant_smi="CO")
        self.assertTrue(self.apply()["is_detected"])
        assignment = self.ns["peak_assignments"][1]
        assignment["mols"].append(self.ns["Chem"].MolFromSmiles("CO"))
        self.assertIsNone(self.apply()["is_peak_id"])
        self.assertTrue((self.df["Assay Yield (%)"] == "N/A").all())
        assignment["mols"].pop()
        self.config["lr_charge"] = float("nan")
        self.assertEqual(self.ns["_resolve_lr_and_is_mmol"](self.meta())[:3], (0.0, 0.0, 0.0))
        self.ns["table_container"].children = self.ns["table_container"].children[:1] + self.ns["table_container"].children[2:]
        self.assertFalse(self.apply()["is_detected"])
        self.config["enabled"] = False
        self.apply()
        self.assertTrue((self.df["RRF"] == "Off").all())

    def test_fitted_primary_eic_separates_a_shared_ion_and_ignores_secondary(self):
        np, pd = self.ns["np"], self.ns["pd"]
        times = np.linspace(0, 12, 81)
        profiles = np.column_stack([np.exp(-((times - rt) / 1.5) ** 2) for rt in (4.5, 6)])
        primary = profiles @ np.array([30_000.0, 8_000.0]) + 1000 + times * 40
        secondary = profiles @ np.array([60_000.0, 15_000.0]) + 2000
        scans = [(t, np.array([101.0, 123.0]), np.array([a, b]))
                 for t, a, b in zip(times, primary, secondary)]
        fitted = {}
        self.ns["_nnls_unmix_ms1_spectra"](scans, times, profiles, pd.DataFrame({"peak_id": [1, 2]}), {}, fitted)
        self.ns["chrom"] = SimpleNamespace(fitted_ms1_eic_areas={1: fitted[0], 2: fitted[1]})
        for pid in (1, 2):
            self.ns["peak_assignments"][pid]["adducts"] = [{"obs_mz": 101.0}, {"obs_mz": 123.0}]
        self.ns["peak_assignments"][3]["adducts"] = [{"obs_mz": 101.0}]
        areas = self.ns["_compute_deconvoluted_eic_areas"]()
        self.assertEqual(set(areas), {1, 2})
        for index, amplitude in enumerate((30_000, 8_000)):
            norm_profile = profiles[:, index] / profiles[:, index].max()
            expectation = amplitude * profiles[:, index].max() * np.sum(
                np.diff(times) * (norm_profile[1:] + norm_profile[:-1]) / 2
            )
            self.assertAlmostEqual(areas[index + 1], expectation, places=4)

    def test_four_argument_widget_call_and_prediction_retains_is_outside_mapping(self):
        self.assertEqual(len(self.make_row(8, "Benchmark", "Reactant", "CO").children), 8)
        predict = Mock(return_value=({"products": [{"name": "Product", "smiles": "CCBr"}]}, {}, 0.0))
        mapper = Mock(return_value=("CO.CCO>>CCBr", 0.99))
        self.ns.update(
            time=time, status_output=contextlib.nullcontext(), clear_output=Mock(), display=Mock(),
            reaction_desc_input=SimpleNamespace(value="Offline test"), chk_pubchem=SimpleNamespace(value=False),
            chk_force_audit=SimpleNamespace(value=False), _species_rationales={}, _last_scheme_state={},
            GEMINI_MODEL="stub", AUTO_AUDIT_CONF_THRESHOLD=0.45, gemini_neon_predict_and_audit=predict,
            run_rxnmapper_v2=mapper, verify_atom_map_rdkit=Mock(return_value=(True, "")),
            _redraw_scheme=Mock(), REACTION_STATE={},
        )
        with contextlib.redirect_stdout(None):
            self.assertTrue(self.ns["run_reaction_prediction"]()["ok"])
        self.assertNotIn("Internal Standard", [role for _, role, _ in predict.call_args.args[1]])
        self.assertEqual(mapper.call_args.args, (["CO", "CCO"], ["CCBr"]))
        self.assertEqual(self.meta()["CC"]["role"], "Internal Standard")
        self.assertEqual(self.meta()["CCBr"]["rrf"], 2.0)
