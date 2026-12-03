"""Prepared solver dependency injection; no fitting at import time."""
import sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
for name in ['_glim_matched_relation_controls_20261011','_glim_joint_relation_certified_solver_20261011','_glim_joint_relation_learning_core_20261011']:
    sys.path.insert(0,str(ROOT/name))
import controls
from contiguous import ContiguousObjective

# Preserve the stream driver's bytecode, inputs, grouping and output format.
# Only replace its explicit solver dependency in a private globals dictionary.
accelerated_bundle_fit=types.FunctionType(controls.bundle_fit.__code__,
    {**controls.bundle_fit.__globals__,'CertifiedObjective':ContiguousObjective},
    name='accelerated_bundle_fit',argdefs=controls.bundle_fit.__defaults__)
