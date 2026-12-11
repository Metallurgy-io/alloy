"""Guard the API inventory against collapsing overloads, aliases or methods."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import json
from types import SimpleNamespace

script = Path(__file__).resolve().parents[1] / "mlx_api_inventory.py"
spec = importlib.util.spec_from_file_location("mlx_api_inventory", script)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class InventoryTests(unittest.TestCase):
    def test_const_data_evidence_does_not_cover_mutable_same_arity_overload(self):
        semantics={k:"reviewed" for k in ("shape","dtype","promotion","broadcasting","execution_context","ownership","transformations","backends")}
        rows=[{"symbol":"data","kind":"cpp_FUNCTION_TEMPLATE","native_parameters":[],"signature":signature,"mapping_status":"requires_semantic_review"} for signature in ("data() : T *()","data() : const T *() const")]
        contract={"symbols":["data"],"semantics":semantics,"safe_rust":[],"conformance_tests":[],"cpp_signatures":["data() : const T *() const"],"coverage_status":"implemented_subset","c_abi":["mlx_array_data_float64"],"remaining":["mutable ownership"]}
        inventory.apply_contracts(rows,[contract],script.parents[1],{})
        self.assertEqual(rows[0]["mapping_status"],"requires_semantic_review")
        self.assertEqual(rows[1]["mapping_status"],"implemented_subset")
        contract["cpp_signatures"]=["data() : missing"]
        with self.assertRaisesRegex(ValueError,"signature selector does not match"):
            inventory.apply_contracts(rows,[contract],script.parents[1],{})

    def test_safe_generic_methods_are_recognized_without_counting_unsafe_access(self):
        self.assertTrue(inventory.safe_rust_function("pub fn prepare<'a>(&'a mut self) {}","prepare"))
        self.assertTrue(inventory.safe_rust_function("pub fn apply(input: &Array) {}","apply"))
        self.assertFalse(inventory.safe_rust_function("pub unsafe fn apply(input: &Array) {}","apply"))
        self.assertFalse(inventory.safe_rust_function("pub fn prepare_other() {}","prepare"))

    def test_cpp_callable_return_arguments_are_not_function_parameters(self):
        actual = [SimpleNamespace(spelling="const std::function<int (int)> &")]
        for kind in ["FUNCTION_DECL","FUNCTION_TEMPLATE"]:
            cursor=SimpleNamespace(kind=SimpleNamespace(name=kind),type=SimpleNamespace(kind=SimpleNamespace(name="FUNCTIONPROTO"),argument_types=lambda:iter(actual)))
            self.assertEqual(inventory.cpp_parameters(cursor),["const std::function<int (int)> &"])
        self.assertEqual(inventory.cpp_parameters(SimpleNamespace(kind=SimpleNamespace(name="STRUCT_DECL"))),[])

    def test_reviewed_cpp_overload_does_not_cover_other_signatures(self):
        semantics = {k:"reviewed" for k in ("shape","dtype","promotion","broadcasting","execution_context","ownership","transformations","backends")}
        rows = [{"symbol":"f","kind":"cpp_FUNCTION_DECL","native_parameters":p,"mapping_status":"requires_semantic_review"} for p in (["const array &","int"],["const array &"]) ]
        contract = {"symbols":["f"],"semantics":semantics,"safe_rust":[],"conformance_tests":[],"cpp_overloads":[["const array &","int"]],"coverage_status":"implemented_subset","c_abi":["mlx_f"],"remaining":["more tests"]}
        inventory.apply_contracts(rows,[contract],script.parents[1],{})
        self.assertEqual(rows[0]["mapping_status"],"implemented_subset")
        self.assertEqual(rows[1]["mapping_status"],"requires_semantic_review")
        contract["cpp_overloads"] = [["missing"]]
        with self.assertRaisesRegex(ValueError,"selector does not match"):
            inventory.apply_contracts(rows,[contract],script.parents[1],{})

    def test_nocapture_output_is_attached_without_counting_ignored_tests(self):
        log = """Running tests/native_numerical.rs (target/debug/deps/native_numerical)
test compare ... Cpu: 252 cases passed
Gpu: 252 cases passed
ok
test unavailable ... ignored, needs hardware
test next ... ok
"""
        self.assertEqual(inventory.passed_rust_tests(log), {
            "crates/mlx-ffi/tests/native_numerical.rs::compare",
            "crates/mlx-ffi/tests/native_numerical.rs::next"})

    def test_single_array_support_cannot_cover_a_vector_overload(self):
        self.assertTrue(inventory.single_array_overload(["const array &", "StreamOrDevice"], 1))
        self.assertFalse(inventory.single_array_overload(["const std::vector<array> &", "StreamOrDevice"], 1))
        self.assertFalse(inventory.single_array_overload(["const array &", "int", "StreamOrDevice"], 1))

    def test_native_macro_registry_keeps_operation_identity(self):
        entries = list(inventory.native_registries((script.parents[1] / "crates/mlx-ffi/src/ops/native.rs").read_text()))
        self.assertEqual(len(entries), 83)
        sort = next(e for e in entries if e["name"] == "sort")
        self.assertEqual((sort["type"], sort["variant"], sort["c_abi"], sort["arity"]), ("Unary", "Sort", "mlx_sort", 1))
        self.assertEqual(len({e["name"] for e in entries}), 83)

    def test_source_changes_invalidate_recorded_native_results(self):
        evidence = {"mlx_version": inventory.VERSION, "mlx_commit": inventory.COMMIT,
                    "source_sha256": {"a.rs": "old"}, "receipts": []}
        with patch.object(inventory, "digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "source changed"):
                inventory.attach_verification([], evidence, script.parents[1])

    def test_pending_receipt_cannot_be_attached_as_passed(self):
        evidence = {"mlx_version": inventory.VERSION, "mlx_commit": inventory.COMMIT,
                    "source_sha256": {}, "receipts": ["pending.json"]}
        with patch.object(Path, "read_text", return_value=json.dumps({"state": "pending", "capture_complete": False})):
            with self.assertRaisesRegex(ValueError, "nonterminal or failing"):
                inventory.attach_verification([], evidence, script.parents[1])

    def test_raw_declarations_and_partial_tests_cannot_pass_completion(self):
        row = {"mapping_status": "requires_semantic_review", "verification_status": "unverified"}
        self.assertEqual(inventory.incomplete_methods([row]), [row])
        row = {"mapping_status": "implemented_subset", "verification_status": "verified"}
        self.assertEqual(inventory.incomplete_methods([row]), [row])

    def test_incomplete_semantic_contract_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "all semantic dimensions"):
            inventory.apply_contracts([], [{"semantics": {"shape": "native"}}], script.parents[1], {})

    def test_autosummary_retains_aliases_properties_and_namespaces(self):
        text = """.. currentmodule:: mlx.core
.. autosummary::
   :toctree: _autosummary

   concat
   concatenate
   array.at
   array.T

.. currentmodule:: mlx.core.fast
.. autosummary::

   rope
   rope
"""
        names = [name for name, _ in inventory.rst_symbols(text)]
        self.assertEqual(names, ["mlx.core.concat", "mlx.core.concatenate",
                                "mlx.core.array.at", "mlx.core.array.T",
                                "mlx.core.fast.rope", "mlx.core.fast.rope"])

    def test_all_twenty_three_document_families_are_required(self):
        self.assertEqual(len(inventory.DOCUMENTS), 23)
        self.assertEqual(len(set(inventory.DOCUMENTS)), 23)
        for name in ("Optimizers", "Tree Utils", "Tensor Parallelism", "Custom Extensions in MLX"):
            self.assertIn(name, inventory.DOCUMENTS)

    def test_actual_upstream_class_methods_and_aliases_are_discovered(self):
        root = script.parents[1]
        path = root / "vendor/mlx/python/mlx/nn/layers/base.py"
        names = {name for name, _, _ in inventory.python_symbols(path, root)}
        self.assertIn("mlx.nn.layers.base.Module.parameters", names)
        self.assertIn("mlx.nn.layers.base.Module.freeze", names)
        self.assertNotIn("mlx.nn.layers.base.Module._validate_keys", names)
        exports = {name: target for name, target, _ in inventory.python_reexports(root / "vendor/mlx/python/mlx/nn/layers/__init__.py", root)}
        self.assertEqual(exports["mlx.nn.layers.Linear"], "mlx.nn.layers.linear.Linear")

    def test_native_attention_declaration_and_alias_sources_are_preserved(self):
        root = script.parents[1]
        bindings = list(inventory.native_python_bindings(root / "vendor/mlx/python/src/fast.cpp", root))
        attention = [b for b in bindings if b["name"] == "binding:fast.scaled_dot_product_attention"]
        self.assertTrue(attention)
        self.assertTrue(any("window_size" in b["source_excerpt"] for b in attention))

    def test_safe_rust_references_capture_fn_pointers_and_macro_registries(self):
        raw_names = {"mlx_fft_fft", "mlx_abs", "mlx_all", "mlx_all_axes"}
        src = """
call_fft_1d(sys::mlx_fft_fft, input);
unary_operations! {
    Abs => mlx_abs = "abs",
}
reduction_operations! {
    All => (mlx_all, mlx_all_axes) = "all",
}
"""
        refs = {name for name, _ in inventory.safe_rust_references(src, raw_names)}
        self.assertEqual(refs, raw_names)


if __name__ == "__main__":
    unittest.main()
