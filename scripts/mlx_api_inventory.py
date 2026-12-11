#!/usr/bin/env python3
"""Inventory the pinned MLX public surface without treating raw FFI as support.

Outputs are diagnostic artifacts: --output must be outside the checkout.
Requires the Python bindings belonging to the selected libclang. No MLX or
Python model code is imported or executed. Public Python compositions are
inspected with ast; C++ overloads are distinct libclang declarations.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
VERSION = "0.32.5"
COMMIT = "cfc675e9e59cb6ee29a647cf8fe87ef844eff879"
DOCUMENTS = (
    "Array", "Operations", "Linear Algebra", "Devices and Streams",
    "Unified Memory", "Lazy Evaluation", "Transforms", "Fast",
    "Custom Extensions in MLX", "Custom Metal Kernels", "Random",
    "Memory Management", "Metal Debugger", "Neural Networks", "Tree Utils",
    "Optimizers", "Linear Regression", "Multi-Layer Perceptron",
    "Data Parallelism", "Tensor Parallelism", "Distributed Communication",
    "Export Functions", "Conversion to NumPy and Other Frameworks",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def location(path, line, root):
    return {"path": str(path.relative_to(root)), "line": line}


def rst_symbols(text):
    """Extract each autosummary occurrence and its currentmodule namespace."""
    module = ""
    active = False
    for line_no, line in enumerate(text.splitlines(), 1):
        match = re.match(r"\.\. currentmodule::\s+(\S+)", line)
        if match:
            module = match[1]
        if line.startswith(".. autosummary::"):
            active = True
            continue
        if not active or not line.strip():
            continue
        if not line[0].isspace():
            active = False
            continue
        name = line.strip()
        if re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+)*", name):
            yield f"{module}.{name}", line_no


def python_symbols(path, root):
    tree = ast.parse(path.read_text())
    module = ".".join(path.relative_to(root / "vendor/mlx/python").with_suffix("").parts)
    if module.endswith(".__init__"):
        module = module.removesuffix(".__init__")
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            yield module + "." + node.name, node, location(path, node.lineno, root)
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not method.name.startswith("_") or method.name in ("__init__", "__call__", "__getitem__", "__setitem__")):
                        yield module + "." + node.name + "." + method.name, method, location(path, method.lineno, root)


def python_reexports(path, root):
    """Keep exported aliases distinct; a matching leaf name proves nothing."""
    module = ".".join(path.relative_to(root / "vendor/mlx/python").with_suffix("").parts)
    module = module.removesuffix(".__init__")
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mlx"):
            for alias in node.names:
                name = alias.asname or alias.name
                if not name.startswith("_"):
                    yield module + "." + name, node.module + "." + alias.name, location(path, node.lineno, root)


def native_python_bindings(path, root):
    """Record binding declarations/overloads even when absent from autosummary.

    This is a source index, not a C++ parser. Ambiguous class/module placement
    stays explicit in the name; qualified mappings require semantic review.
    """
    text = path.read_text()
    pattern = r'\.\s*(def(?:_static|_prop_ro|_prop_rw|_ro|_rw)?|attr)\s*\(\s*"([^"\n]+)"'
    matches = list(re.finditer(pattern, text))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        stanza = text[match.start():end]
        signature = re.findall(r'"(def [^"\n]+)"', stanza)
        yield {"name": f"binding:{path.stem}.{match[2]}",
               "signature": " | ".join(signature) or match.group(0),
               "source": location(path, text.count("\n", 0, match.start()) + 1, root),
               "declaration_kind": match[1], "source_excerpt": stanza}


def cpp_parameters(cursor):
    """Use the function type, not return-callable parameters exposed as children.

    libclang exposes parameters of std::function return types as PARM_DECL
    children too. get_arguments() also omits function-template arguments.
    The FUNCTIONPROTO type supplies the actual signature in both cases.
    """
    if cursor.kind.name not in {"FUNCTION_DECL", "FUNCTION_TEMPLATE", "CXX_METHOD", "CONSTRUCTOR", "CONVERSION_FUNCTION"}:
        return []
    if cursor.type.kind.name != "FUNCTIONPROTO":
        raise ValueError(f"unable to extract function parameters: {cursor.spelling}")
    return [argument.spelling for argument in cursor.type.argument_types()]


def cpp_symbols(root, clang_python, clang_library, output):
    sys.path.insert(0, str(clang_python))
    from clang import cindex
    cindex.Config.set_library_file(str(clang_library))
    index = cindex.Index.create()
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip() if sys.platform == "darwin" else None
    args = ["-x", "c++", "-std=c++17", "-I" + str(root / "vendor/mlx"), "-I" + str(root / "vendor/fmt/include"), "-I" + str(root / "vendor/json/include")]
    # libclang cannot infer its builtin header directory from a Python caller.
    # Ask the driver shipped beside the selected library, not a different
    # compiler from PATH (which can disagree with the library's resource ABI).
    driver = clang_library.parent.parent / "bin/clang"
    resource = subprocess.check_output([str(driver), "-print-resource-dir"], text=True).strip()
    args += ["-resource-dir", resource]
    if sdk:
        args += ["-isysroot", sdk]
    name = str(output / "inventory-input.cpp")
    tu = index.parse(name, args=args, unsaved_files=[(name, '#include "mlx/mlx.h"\n')], options=cindex.TranslationUnit.PARSE_SKIP_FUNCTION_BODIES)
    errors = [str(d) for d in tu.diagnostics if d.severity >= cindex.Diagnostic.Error]
    if errors:
        raise RuntimeError("C++ inventory parse failed; refusing partial extraction:\n" + "\n".join(errors))
    kinds = {cindex.CursorKind.FUNCTION_DECL, cindex.CursorKind.FUNCTION_TEMPLATE,
             cindex.CursorKind.CXX_METHOD, cindex.CursorKind.CONSTRUCTOR,
             cindex.CursorKind.CONVERSION_FUNCTION, cindex.CursorKind.CLASS_DECL,
             cindex.CursorKind.STRUCT_DECL, cindex.CursorKind.CLASS_TEMPLATE,
             cindex.CursorKind.ENUM_DECL, cindex.CursorKind.TYPE_ALIAS_DECL,
             cindex.CursorKind.TYPEDEF_DECL, cindex.CursorKind.VAR_DECL,
             cindex.CursorKind.FIELD_DECL}
    def walk(cursor, parents=()):
        for child in cursor.get_children():
            if child.kind == cindex.CursorKind.NAMESPACE and child.spelling not in ("mlx", "core") and not parents:
                continue
            if not child.location.file:
                continue
            path = Path(child.location.file.name).resolve()
            if not path.is_relative_to(root / "vendor/mlx/mlx"):
                continue
            if child.spelling in ("detail", "detail_", "internal") and child.kind == cindex.CursorKind.NAMESPACE:
                continue
            if child.access_specifier in (cindex.AccessSpecifier.PRIVATE, cindex.AccessSpecifier.PROTECTED):
                continue
            scope = parents + ((child.spelling,) if child.spelling else ())
            if child.kind in kinds and child.spelling:
                parameters = cpp_parameters(child)
                signature = child.spelling + "(" + ", ".join(parameters) + ")" if child.type.kind.name == "FUNCTIONPROTO" else child.displayname
                yield {"symbol": "::".join(scope), "signature": signature,
                       "type": child.type.spelling, "usr": child.get_usr(),
                       "kind": child.kind.name, "source": location(path, child.location.line, root),
                       "parameters": parameters,
                       "contract": child.raw_comment or "", "is_definition": child.is_definition()}
            if child.kind in (cindex.CursorKind.NAMESPACE, cindex.CursorKind.CLASS_DECL,
                              cindex.CursorKind.STRUCT_DECL, cindex.CursorKind.CLASS_TEMPLATE):
                yield from walk(child, scope)
    return list(walk(tu.cursor)), args


def native_leaf(symbol):
    return symbol.replace("::", ".").split(".")[-1]


def safe_rust_function(text, name):
    """Recognize a public safe function, including lifetime/type parameters."""
    return re.search(r"\bpub\s+fn\s+" + re.escape(name) + r"\s*(?:<[^>]+>\s*)?\(", text) is not None


def apply_contracts(rows, contracts, root, sources):
    """Attach reviewed semantics, never infer conformance from names/call sites."""
    by_symbol = {}
    for row in rows:
        by_symbol.setdefault(row["symbol"], []).append(row)
    for contract in contracts:
        required = {"shape", "dtype", "promotion", "broadcasting", "execution_context", "ownership", "transformations", "backends"}
        if set(contract["semantics"]) != required or not all(contract["semantics"].values()):
            raise ValueError("reviewed contract must specify all semantic dimensions")
        selectors = contract.get("cpp_overloads")
        if selectors is not None:
            available = [row.get("native_parameters") for symbol in contract["symbols"]
                         for row in by_symbol.get(symbol, []) if row["kind"].startswith("cpp_")]
            if not selectors or any(selector not in available for selector in selectors):
                raise ValueError("reviewed C++ overload selector does not match upstream")
        signatures = contract.get("cpp_signatures")
        if signatures is not None:
            available = [row.get("signature") for symbol in contract["symbols"]
                         for row in by_symbol.get(symbol, []) if row["kind"].startswith("cpp_")]
            if not signatures or any(signature not in available for signature in signatures):
                raise ValueError("reviewed C++ signature selector does not match upstream")
        for interface in contract["safe_rust"]:
            path = root / interface["path"]
            if not safe_rust_function(path.read_text(),interface["function"]):
                raise ValueError(f"safe Rust function missing: {interface}")
            sources[interface["path"]] = digest(path)
        for test in contract["conformance_tests"]:
            path, name = test.split("::", 1)
            text = (root / path).read_text()
            if not re.search(r"fn\s+" + re.escape(name) + r"\s*\(", text):
                raise ValueError(f"conformance test missing: {test}")
            sources[path] = digest(root / path)
        for symbol in contract["symbols"]:
            if symbol not in by_symbol:
                raise ValueError(f"reviewed symbol missing from upstream extraction: {symbol}")
            for row in by_symbol[symbol]:
                if selectors is not None and row["kind"].startswith("cpp_") and row.get("native_parameters") not in selectors:
                    continue
                if signatures is not None and row["kind"].startswith("cpp_") and row.get("signature") not in signatures:
                    continue
                row["mapping_status"] = contract["coverage_status"]
                row["c_abi"] = contract["c_abi"]
                row["safe_rust"] = contract["safe_rust"]
                row["semantics"] = {k: {"status": "reviewed", "contract": v} for k, v in contract["semantics"].items()}
                row["conformance_tests"] = contract["conformance_tests"]
                row["remaining"] = contract["remaining"]
                # A declaration is not an execution receipt; actual verification
                # belongs to the run evidence, never this source-only manifest.


def incomplete_methods(rows):
    return [r for r in rows if r["mapping_status"] != "complete" or r["verification_status"] != "verified"]


def safe_rust_references(text, raw_names):
    """Find direct, function-pointer, and macro-registry references to raw FFI fns."""
    for match in re.finditer(r"\bsys::(_?mlx_\w+)\b", text):
        if match[1] in raw_names:
            yield match[1], text.count("\n", 0, match.start()) + 1
    for category in ("unary", "binary", "reduction"):
        block = re.search(category + r"_operations!\s*\{(.*?)\n\}", text, re.S)
        if block is None:
            continue
        for match in re.finditer(r"\b(_?mlx_\w+)\b", block[1]):
            if match[1] in raw_names:
                yield match[1], text.count("\n", 0, block.start(1) + match.start()) + 1


def native_registries(text):
    """Read the literal typed-operation registries, not macro placeholders."""
    for category, arity in (("unary", 1), ("binary", 2)):
        block = re.search(category + r"_operations!\s*\{(.*?)\n\}", text, re.S)
        if block is None:
            raise ValueError(f"missing native {category} operation registry")
        for match in re.finditer(r'(\w+)\s*=>\s*(mlx_\w+)\s*=\s*"(\w+)"', block[1]):
            yield {"type": category.title(), "variant": match[1], "c_abi": match[2],
                   "name": match[3], "arity": arity,
                   "line": text.count("\n", 0, block.start(1) + match.start()) + 1}


def single_array_overload(parameters, arity):
    """A single-array ABI cannot implement vector-of-arrays overloads."""
    return (len(parameters) == arity + 1
            and all(re.fullmatch(r"(?:const\s+)?(?:mlx::core::)?array\s*&?", p) for p in parameters[:-1])
            and "StreamOrDevice" in parameters[-1])


def passed_rust_tests(log):
    """Handle serial libtest output, including --nocapture diagnostic lines."""
    source = None
    pending = None
    passed = set()
    for line in log.splitlines():
        section = re.search(r"Running (tests/\S+\.rs)", line)
        if section:
            source = "crates/mlx-ffi/" + section[1]
            pending = None
        test = re.match(r"test (\S+) \.\.\.\s*(.*)$", line)
        if test and source:
            pending = None
            if test[2].startswith("ignored"):
                continue
            key = source + "::" + test[1]
            if test[2] == "ok":
                passed.add(key)
            elif test[2] != "FAILED":
                pending = key
        elif line == "ok" and pending:
            passed.add(pending)
            pending = None
        elif line == "FAILED":
            pending = None
    return passed


def attach_verification(rows, evidence, root):
    """Attach terminal test evidence only when the recorded sources still match.

    This proves the listed cases ran; it does not upgrade partial semantic or
    transformation coverage to a completed public method.
    """
    if evidence["mlx_version"] != VERSION or evidence["mlx_commit"] != COMMIT:
        raise ValueError("test evidence targets another MLX revision")
    for path, expected in evidence["source_sha256"].items():
        if digest(root / path) != expected:
            raise ValueError(f"test evidence source changed: {path}")
    passed = {}
    for receipt_path in evidence["receipts"]:
        receipt_path = Path(receipt_path)
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("capture_complete") is not True or receipt.get("exit_code") != 0 or receipt.get("state") != "passed":
            raise ValueError(f"nonterminal or failing test receipt: {receipt_path}")
        if "cargo test" not in receipt["original_command"]:
            raise ValueError(f"receipt is not a cargo test invocation: {receipt_path}")
        terminal = receipt["outputs"]["terminal"]
        log = Path(terminal["path"])
        if digest(log) != terminal["sha256"]:
            raise ValueError(f"test output changed: {log}")
        for test in passed_rust_tests(log.read_text()):
            passed[test] = {"receipt": str(receipt_path), "receipt_sha256": digest(receipt_path)}
    for row in rows:
        matches = {test: passed[test] for test in row["conformance_tests"] if test in passed}
        if not matches:
            continue
        required_sources = {test.split("::", 1)[0] for test in matches}
        required_sources.update(interface["path"] for interface in row.get("safe_rust", []))
        if not required_sources.issubset(evidence["source_sha256"]):
            raise ValueError(f"test evidence omits source identities: {row['symbol']}")
        row["observed_tests"] = matches
        row["verification_status"] = "observed_subset"
        if (len(matches) == len(row["conformance_tests"]) and row["mapping_status"] == "complete" and not row.get("remaining")):
            row["verification_status"] = "verified"


def collect(root, output, clang_python, clang_library):
    pins = (root / "PINS.md").read_text()
    if COMMIT not in pins or "v" + VERSION not in pins:
        raise ValueError("PINS.md does not identify the required MLX revision")
    sources = {}
    documents = []
    for title in DOCUMENTS:
        path = root / "resources" / f"{title} — MLX {VERSION} documentation.pdf"
        if not path.is_file():
            raise ValueError(f"missing required document: {path}")
        result = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True)
        text_path = output / (title + ".txt")
        text_path.write_text(result.stdout)
        sources[str(path.relative_to(root))] = digest(path)
        documents.append({"title": title, "source": str(path.relative_to(root)),
                          "sha256": digest(path), "extracted_text": str(text_path),
                          "extraction_stderr": result.stderr,
                          "review_status": "unreviewed"})
    docs = {}
    for path in sorted((root / "vendor/mlx/docs/src").rglob("*.rst")):
        for name, line in rst_symbols(path.read_text()):
            docs.setdefault(name, []).append(location(path, line, root))
            sources[str(path.relative_to(root))] = digest(path)
    python = {}
    reexports = []
    for path in sorted((root / "vendor/mlx/python/mlx").rglob("*.py")):
        for name, node, source in python_symbols(path, root):
            python[name] = {"source": source, "signature": ast.unparse(node.args) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else node.name,
                            "contract": ast.get_docstring(node) or ""}
            sources[str(path.relative_to(root))] = digest(path)
        reexports.extend(python_reexports(path, root))
    cpp, clang_args = cpp_symbols(root, clang_python, clang_library, output)
    c_headers = {}
    for path in sorted((root / "vendor/mlx-c/mlx/c").glob("*.h")) + [root / "crates/mlx-ffi/native/bridge.h"]:
        for match in re.finditer(r"\b(_?mlx_\w+)\s*\(", path.read_text()):
            c_headers.setdefault(match[1], []).append(location(path, path.read_text().count("\n", 0, match.start()) + 1, root))
        sources[str(path.relative_to(root))] = digest(path)
    raw = (root / "crates/mlx-ffi/src/bindings.rs").read_text()
    raw_names = set(re.findall(r"pub fn (_?mlx_\w+)\s*\(", raw))
    safe_candidates = {}
    for path in sorted((root / "crates/mlx-ffi/src").rglob("*.rs")):
        if path.name == "bindings.rs":
            continue
        text = path.read_text()
        # These are call sites to review, deliberately not proof of safe coverage.
        for symbol, line in safe_rust_references(text, raw_names):
            safe_candidates.setdefault(symbol, []).append(location(path, line, root))
        sources[str(path.relative_to(root))] = digest(path)
    rows = []
    def append(name, kind, upstream, signature, contract, documentation):
        leaf = native_leaf(name)
        c_names = sorted(n for n in c_headers if n == "mlx_" + leaf or n.endswith("_" + leaf))
        rows.append({"id": hashlib.sha256((kind + name + signature + json.dumps(upstream, sort_keys=True)).encode()).hexdigest()[:20],
                     "symbol": name, "kind": kind, "signature": signature,
                     "upstream": upstream, "documentation": documentation,
                     "upstream_contract": contract,
                     "c_abi_candidates": {n: c_headers[n] for n in c_names},
                     "raw_rust_candidates": [n for n in c_names if n in raw_names],
                     "safe_rust_call_candidates": {n: safe_candidates[n] for n in c_names if n in safe_candidates},
                     "mapping_status": "requires_semantic_review",
                     "semantics": {k: {"status": "unreviewed", "source": upstream} for k in ("shape", "dtype", "promotion", "broadcasting", "execution_context", "ownership", "transformations", "backends")},
                     "conformance_tests": [], "verification_status": "unverified"})
    for item in cpp:
        name = item["symbol"]
        append(name, "cpp_" + item["kind"], item["source"], item["signature"] + " : " + item["type"], item["contract"], docs.get(name.replace("::", "."), []))
        rows[-1]["native_parameters"] = item["parameters"]
        path = root / item["source"]["path"]
        sources[str(path.relative_to(root))] = digest(path)
    for name, item in python.items():
        append(name, "python_composition", item["source"], item["signature"], item["contract"], docs.get(name, []))
    for name, target, source in reexports:
        append(name, "python_reexport", source, target, "Explicit upstream re-export; wildcard exports require expansion.", docs.get(name, []))
    for path in sorted((root / "vendor/mlx/python/src").glob("*.cpp")):
        for binding in native_python_bindings(path, root):
            append(binding["name"], "python_native_binding", binding["source"], binding["signature"], binding["source_excerpt"], [])
        sources[str(path.relative_to(root))] = digest(path)
    for name, refs in sorted(docs.items()):
        # Keep aliases and properties as separate obligations even when a C++
        # symbol or Python composition appears to have the same short name.
        append(name, "documented_api", refs[0], name, "", refs)
    for document in documents:
        append(document["title"], "documentation_facility", {"path": document["source"], "line": 1},
               document["title"], "Review the extracted complete document for lifecycle, examples, and non-method obligations.", [])
    registry_path = root / "crates/mlx-ffi/src/ops/native.rs"
    fixture_path = root / "crates/mlx-ffi/tests/fixtures/mlx0325.tsv"
    examples = {}
    for line in fixture_path.read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        columns = line.split("\t")
        if len(columns) != 10:
            raise ValueError("malformed independent numerical fixture")
        examples.setdefault(columns[0], []).append({"input_dtype": columns[1], "input_shape": columns[2],
            "other_dtype": columns[4], "other_shape": columns[5], "output_dtype": columns[7], "output_shape": columns[8]})
    for op in native_registries(registry_path.read_text()):
        if op["c_abi"] not in c_headers or op["c_abi"] not in raw_names:
            raise ValueError(f"native registry has no declared ABI: {op}")
        for row in rows:
            if row["symbol"] != "mlx::core::" + op["name"] or not row["kind"].startswith("cpp_"):
                continue
            parameters = row.get("native_parameters", [])
            if not single_array_overload(parameters, op["arity"]):
                continue  # Other overloads remain separate open obligations.
            row["mapping_status"] = "implemented_subset"
            row["c_abi"] = [op["c_abi"]]
            row["safe_rust"] = [{"path": str(registry_path.relative_to(root)), "type": op["type"], "variant": op["variant"], "function": "apply", "line": op["line"]}]
            row["independent_shape_dtype_cases"] = examples.get(op["name"], [])
            row["conformance_tests"] = ["crates/mlx-ffi/tests/native_numerical.rs::dtype_general_operations_match_independent_mlx0325_reference"]
            row["remaining"] = ["Transformation conformance", "Additional applicable shapes, dtype/promotion pairs and failure cases", "Unavailable backend coverage"]
            row["semantics"]["execution_context"] = {"status": "reviewed", "contract": "Caller-supplied stream forwarded directly; MLX owns execution and backend dispatch."}
            row["semantics"]["ownership"] = {"status": "reviewed", "contract": "Borrow inputs; native graph retains dependencies; return uniquely owned PendingArray result with error-path cleanup."}
            row["semantics"]["dtype"] = {"status": "reviewed_subset", "contract": "No Rust-side cast. Independent fixture rows record concrete native input/output dtypes; remaining dtype cases stay open."}
            row["semantics"]["shape"] = {"status": "reviewed_subset", "contract": "Native overload semantics. Independent fixture rows record concrete input/output shapes. No-axis sort and argsort flatten."}
    sources[str(fixture_path.relative_to(root))] = digest(fixture_path)
    sources["crates/mlx-ffi/tests/native_numerical.rs"] = digest(root / "crates/mlx-ffi/tests/native_numerical.rs")
    sources["PINS.md"] = digest(root / "PINS.md")
    sources["crates/mlx-ffi/src/bindings.rs"] = digest(root / "crates/mlx-ffi/src/bindings.rs")
    contract_path = root / "crates/mlx-ffi/coverage/semantics.json"
    reviewed = json.loads(contract_path.read_text())
    if reviewed["mlx_version"] != VERSION:
        raise ValueError("reviewed semantics target a different MLX version")
    apply_contracts(rows, reviewed["contracts"], root, sources)
    sources[str(contract_path.relative_to(root))] = digest(contract_path)
    return {"schema_version": 1, "mlx_version": VERSION, "mlx_commit": COMMIT,
            "scope": "public C++ declarations, Python compositions and documented APIs; mappings require review",
            "extraction_scope": {"cpp_entry_header": "mlx/mlx.h and transitive MLX headers",
                "excluded_namespaces": ["detail", "detail_", "internal", "std"],
                "python": "public AST definitions/re-exports and indexed native binding declarations",
                "remaining_inventory_review": "Review linked documentation facilities, inherited/specialized APIs and ambiguous Python binding qualification before claiming exhaustive semantic coverage."},
            "completion_status": "open", "documents": documents, "source_sha256": sources,
            "clang": {"library": str(clang_library), "python": str(clang_python), "args": clang_args},
            "counts": dict(Counter(row["kind"] for row in rows)), "methods": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clang-python", type=Path, required=True)
    parser.add_argument("--clang-library", type=Path, required=True)
    parser.add_argument("--check-complete", action="store_true", help="fail while safe coverage or actual conformance remains open")
    parser.add_argument("--verification", type=Path, help="terminal test receipts and their recorded source identities")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        parser.error("generated inventory/evidence must be outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    result = collect(root, output, args.clang_python, args.clang_library)
    if args.verification:
        attach_verification(result["methods"], json.loads(args.verification.read_text()), root)
    result["completion_status"] = "open" if incomplete_methods(result["methods"]) else "complete"
    path = output / "public-api.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"path": str(path), "documents": len(result["documents"]), "counts": result["counts"], "completion_status": result["completion_status"]}))
    if args.check_complete:
        missing = incomplete_methods(result["methods"])
        if missing:
            print(f"public API completion gate: {len(missing)} obligations remain open", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
