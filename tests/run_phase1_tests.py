#!/usr/bin/env python3
"""Runner unificado de tests de Fase 1 con progreso numérico lineal @@TP para testspane-run."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(TESTS_DIR))


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


class _TpTestResult(unittest.TestResult):
    def __init__(self, total: int):
        super().__init__()
        self.total = total
        self.done = 0
        self.passed = 0
        self._cur_ok = True

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._cur_ok = True

    def addError(self, test, err) -> None:  # type: ignore[override]
        super().addError(test, err)
        self._cur_ok = False
        print(self.errors[-1][1], file=sys.stderr, flush=True)

    def addFailure(self, test, err) -> None:  # type: ignore[override]
        super().addFailure(test, err)
        self._cur_ok = False
        print(self.failures[-1][1], file=sys.stderr, flush=True)

    def stopTest(self, test: unittest.TestCase) -> None:
        super().stopTest(test)
        self.done += 1
        if self._cur_ok:
            self.passed += 1
        name = test.id().split(".")[-1]
        st = "ok" if self._cur_ok else "MAL"
        tp(f'hecho={self.done} total={self.total} unidad=casos detalle="{name} ({st})"')


def run_suite_phase(phase_name: str, module_name: str, timeout_s: int = 120) -> tuple[int, int]:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(module_name)
    total = suite.countTestCases()
    tp(f'fase={phase_name} tope={timeout_s} detalle="Ejecutando {module_name}"')
    tp(f'hecho=0 total={total} unidad=casos detalle="Iniciando {phase_name}"')

    res = _TpTestResult(total)
    suite.run(res)

    failed = len(res.failures) + len(res.errors)
    status = "ok" if failed == 0 else "MAL"
    tp(f'resultado="{status} {phase_name}: {res.passed}/{total} casos"')
    return res.passed, failed


def main() -> int:
    tp("pasos=paridad_binaria,roundtrip_quant,invariancia_codi")
    phases = [
        ("paridad_binaria", "test_format_parity"),
        ("roundtrip_quant", "test_quant_roundtrip"),
        ("invariancia_codi", "test_hadamard_codi_oracle"),
    ]
    total_passed = 0
    total_failed = 0
    for phase_name, mod_name in phases:
        p, f = run_suite_phase(phase_name, mod_name)
        total_passed += p
        total_failed += f

    print(f"\n[Fase 1] Resumen: {total_passed} pasados, {total_failed} fallidos.", flush=True)
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
