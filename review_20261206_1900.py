#!/usr/bin/env python3
"""Comprehensive code review for cage-attention (2026-12-06 19:00)."""

import ast
import os
import re
import json
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).parent
CORE_PKG = REPO_ROOT / "cage"
REPORT_PATH = REPO_ROOT / "reviews" / "CODE_REVIEW_2026-12-06_1900.md"

findings = []

# ── 1. AST-based static analysis ──────────────────────────────────────
class BugFinder(ast.NodeVisitor):
    def __init__(self, filepath):
        self.filepath = filepath
        self.func_stack = []

    def visit_ExceptHandler(self, node):
        if node.type is None:
            findings.append({
                "file": str(self.filepath.relative_to(REPO_ROOT)),
                "line": node.lineno,
                "severity": "warning",
                "category": "bare-except",
                "message": "Bare except clause catches all exceptions including SystemExit/KeyboardInterrupt."
            })
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.func_stack.append(node.name)
        for default in node.args.defaults + node.args.kw_defaults:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                findings.append({
                    "file": str(self.filepath.relative_to(REPO_ROOT)),
                    "line": default.lineno,
                    "severity": "warning",
                    "category": "mutable-default",
                    "message": f"Mutable default argument in '{node.name}'. Use None and create inside function."
                })
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_Compare(self, node):
        for op, comparator in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comparator, ast.Constant) and comparator.value is None:
                findings.append({
                    "file": str(self.filepath.relative_to(REPO_ROOT)),
                    "line": node.lineno,
                    "severity": "info",
                    "category": "none-comparison",
                    "message": "Use 'is None' / 'is not None' instead of '== None' / '!= None'."
                })
        self.generic_visit(node)

    def visit_Assert(self, node):
        if isinstance(node.test, ast.Tuple) and len(node.test.elts) >= 2:
            findings.append({
                "file": str(self.filepath.relative_to(REPO_ROOT)),
                "line": node.lineno,
                "severity": "error",
                "category": "assert-tuple",
                "message": "assert with tuple always passes. Likely meant 'assert condition, message'."
            })
        self.generic_visit(node)


def check_text_patterns(filepath, source):
    lines = source.split('\n')
    for i, line in enumerate(lines, 1):
        stripped = line.strip()

        if re.search(r'/ (len\(|\.size\(|\.shape\[)', stripped) and 'max(' not in stripped:
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "warning",
                "category": "division-by-zero",
                "message": f"Potential division by zero: '{stripped[:80]}'."
            })

        if re.search(r'(torch\.manual_seed|random\.seed|np\.random\.seed)\(\d+\)', stripped):
            if 'config' not in stripped.lower() and 'args' not in stripped.lower():
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": i,
                    "severity": "info",
                    "category": "hardcoded-seed",
                    "message": "Hardcoded random seed. Consider making it configurable."
                })

        if '.numpy()' in stripped and '.detach()' not in stripped:
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "warning",
                "category": "numpy-no-detach",
                "message": ".numpy() called without .detach(). May fail if tensor requires grad."
            })

        if re.search(r'#\s*(TODO|FIXME|HACK|XXX)\b', stripped, re.IGNORECASE):
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "info",
                "category": "todo-marker",
                "message": f"Unresolved marker: '{stripped[:80]}'"
            })

        if re.search(r'torch\.softmax\([^,)]+\)', stripped) and 'dim=' not in stripped:
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "warning",
                "category": "softmax-no-dim",
                "message": "torch.softmax without explicit dim argument."
            })

        if re.search(r'\.add_\(|\.mul_\(|\.sub_\(|\.div_\(', stripped):
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "info",
                "category": "inplace-op",
                "message": "In-place operation may cause issues with autograd."
            })


def check_methodology(filepath, source):
    content_lower = source.lower()

    if 'train' in content_lower and 'test' in content_lower:
        if 'shuffle' in content_lower and 'split' in content_lower:
            if 'seed' not in content_lower:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "data-leakage-risk",
                    "message": "Train/test split with shuffle but no fixed seed. Results may not be reproducible."
                })

    if 'eval' in content_lower or 'test' in content_lower:
        if 'model.eval()' in source:
            if 'torch.no_grad()' not in source and 'torch.inference_mode()' not in source:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "eval-without-nograd",
                    "message": "Model in eval mode but no torch.no_grad() found. Wastes memory/compute."
                })

    if 'attention' in filepath.stem.lower():
        if 'sqrt' not in content_lower and 'scale' not in content_lower:
            if 'matmul' in content_lower or '@' in source:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "attention-scaling-check",
                    "message": "Verify attention scores are scaled by sqrt(d_k) to prevent gradient vanishing."
                })

    # Check for normalization consistency
    if 'norm' in filepath.stem.lower() or 'layer' in content_lower:
        if 'eps' not in content_lower and 'epsilon' not in content_lower:
            if 'std' in content_lower or 'var' in content_lower:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "missing-epsilon",
                    "message": "Normalization computation without epsilon for numerical stability. Division by near-zero variance may cause NaN."
                })


def analyze_file(filepath):
    try:
        source = filepath.read_text(encoding='utf-8')
    except Exception as e:
        findings.append({
            "file": str(filepath.relative_to(REPO_ROOT)),
            "line": 0,
            "severity": "error",
            "category": "read-error",
            "message": f"Could not read file: {e}"
        })
        return

    try:
        tree = ast.parse(source)
        finder = BugFinder(filepath)
        finder.visit(tree)
    except SyntaxError as e:
        findings.append({
            "file": str(filepath.relative_to(REPO_ROOT)),
            "line": e.lineno or 0,
            "severity": "error",
            "category": "syntax-error",
            "message": f"Syntax error: {e.msg}"
        })

    check_text_patterns(filepath, source)
    check_methodology(filepath, source)


def main():
    py_files = list(CORE_PKG.rglob("*.py"))
    py_files += list(REPO_ROOT.glob("*.py"))
    py_files = [f for f in py_files if 'review_' not in f.name and '__pycache__' not in str(f)]

    # Also check tests/
    tests_dir = REPO_ROOT / "tests"
    if tests_dir.exists():
        py_files += list(tests_dir.rglob("*.py"))

    print(f"Analyzing {len(py_files)} Python files...")
    for f in sorted(py_files):
        analyze_file(f)

    severity_order = {"error": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda x: (severity_order.get(x["severity"], 3), x["file"], x["line"]))

    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    infos = [f for f in findings if f["severity"] == "info"]

    report_lines = [
        "# Code Review Report — cage-attention",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Reviewer**: Automated Code Review Agent",
        f"**Scope**: Full repository analysis (cage/ package + tests + top-level scripts)",
        "",
        "## Summary",
        "",
        f"| Severity | Count |",
        f"|----------|-------|",
        f"| Error    | {len(errors)}     |",
        f"| Warning  | {len(warnings)}     |",
        f"| Info     | {len(infos)}     |",
        f"| **Total**| **{len(findings)}** |",
        "",
    ]

    if errors:
        report_lines.append("## Errors (Must Fix)")
        report_lines.append("")
        for f in errors:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if warnings:
        report_lines.append("## Warnings (Should Fix)")
        report_lines.append("")
        for f in warnings:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if infos:
        report_lines.append("## Info (Suggestions)")
        report_lines.append("")
        for f in infos:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if not findings:
        report_lines.append("## Result")
        report_lines.append("")
        report_lines.append("No issues found. The codebase appears clean.")
        report_lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_content = '\n'.join(report_lines)
    REPORT_PATH.write_text(report_content, encoding='utf-8')
    print(f"\nReport written to {REPORT_PATH}")
    print(f"Total findings: {len(findings)} (errors={len(errors)}, warnings={len(warnings)}, infos={len(infos)})")

    json_path = REPO_ROOT / "reviews" / "CODE_REVIEW_2026-12-06_1900.json"
    json_path.write_text(json.dumps({
        "date": datetime.now().isoformat(),
        "repo": "cage-attention",
        "findings": findings,
        "summary": {"errors": len(errors), "warnings": len(warnings), "infos": len(infos)}
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    return findings


if __name__ == "__main__":
    main()
