"""Audit saved results and package-local provenance; never run the experiment."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import math
import platform
import sys
import numpy as np
import scipy
from rate_estimation import RATES, METHODS, SCENARIOS
from rate_estimation_experiment import summarize

ROOT = Path(__file__).resolve().parents[1]
MEAN_CI_FIELDS = {'mean_estimate_ci95_low', 'mean_estimate_ci95_high'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_number(key, actual, recorded):
    # Only Student-t endpoints get extra absolute tolerance for SciPy roundoff.
    tolerance = 1e-10 if key in MEAN_CI_FIELDS else 1e-12
    return math.isclose(actual, recorded, rel_tol=0., abs_tol=tolerance)


def runner_calculation_ast(source):
    """Ignore ONLY the root-directory assignment and two CLI path defaults."""
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'ROOT')]
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument' and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ('--output-dir', '--report-dir')):
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant('PACKAGE_RELATIVE_PATH')
    return ast.dump(tree, include_attributes=False)


def audit_execution_sources(root, hashes):
    changes = []
    for relative, executed_hash in hashes.items():
        current = root/'code'/relative
        current_hash = digest(current)
        if current_hash != executed_hash:
            assert relative == 'rate_estimation_experiment.py', ('Execution source changed', relative)
            original = root/'document/provenance_history/rate_estimation_experiment.py.executed.txt'
            assert original.is_file(), 'Missing package-local executed runner snapshot'
            assert digest(original) == executed_hash, 'Executed runner snapshot hash mismatch'
            assert runner_calculation_ast(original.read_text()) == runner_calculation_ast(current.read_text()), \
                'Runner calculation changed beyond permitted directory defaults'
            changes.append(dict(file=relative, executed_sha256=executed_hash,
                current_sha256=current_hash, reason='directory root and CLI output/report defaults only',
                calculation_ast_matches=True))
    return changes


def audit_package(root):
    path = root/'package_manifest.json'
    if not path.exists():
        return {'status': 'not_packaged', 'note': 'No file-integrity manifest; source/data audit still runs.'}
    manifest = json.loads(path.read_text())
    for relative, expected in manifest['files_sha256'].items():
        file = root/relative
        assert file.is_file() and digest(file) == expected, ('Package file changed or missing', relative)
    return {'status': 'passed', 'files_checked': len(manifest['files_sha256']),
            'meaning': 'SHA-256 file integrity, not a signature or external authentication'}


def validate(output, root=ROOT):
    root, output = Path(root).resolve(), Path(output).resolve()
    meta = json.loads((output/'metadata.json').read_text())
    assert meta['status'] == 'complete'
    with (output/'rate_estimates.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    fields = ['true_rate','n_observations','history','attack_rate_estimate','absolute_error',
        'signed_error','squared_error','rate_ci_low','rate_ci_high','elapsed_seconds']
    for row in rows:
        for key in fields:
            row[key] = float(row[key]) if row[key] else None
        row['rate_ci_covers_true'] = row['rate_ci_covers_true'] == 'True'
        estimate, p = row['attack_rate_estimate'], row['true_rate']
        if row['status'] == 'ok':
            assert estimate is not None and np.isfinite(estimate) and 0 <= estimate <= 1
            for key, value in [('absolute_error',abs(estimate-p)), ('signed_error',estimate-p),
                               ('squared_error',(estimate-p)**2)]:
                assert same_number(key, row[key], value), (key, row)
        else:
            assert estimate is None
        if row['rate_ci_status'] == 'ok':
            low, high = row['rate_ci_low'], row['rate_ci_high']
            assert 0 <= low <= high <= 1
            assert row['rate_ci_covers_true'] == (low <= p <= high)
        else:
            assert row['rate_ci_low'] is None and row['rate_ci_high'] is None
    assert len(rows) == meta['estimate_rows']
    assert sum(row['status'] != 'ok' for row in rows) == meta['failed_estimates']
    keys = [tuple(row[k] for k in ['scenario','true_rate','history','n_observations','method']) for row in rows]
    assert len(set(keys)) == len(keys)
    summaries = summarize(rows)
    payload = json.loads((output/'report_data.json').read_text())
    assert len(summaries) == len(payload['summary'])
    for actual, recorded in zip(summaries, payload['summary']):
        for key, value in actual.items():
            if isinstance(value, float):
                assert same_number(key,value,recorded[key]), (key,value,recorded[key])
            else:
                assert value == recorded[key], (key,value,recorded[key])
    for scenario in SCENARIOS:
        for p in RATES:
            for method in METHODS:
                group = [row for row in rows if row['scenario'] == scenario.name and row['true_rate'] == p
                    and row['method'] == method and row['n_observations'] == meta['configuration']['max_observations']]
                assert len(group) == meta['configuration']['trials']
    histories = json.loads((output/'history_provenance.json').read_text())
    assert len(histories) == meta['histories']
    for role in ['reference','cal_h','cal_g','mixture']:
        values = [history['sample_hashes'][role] for history in histories]
        assert len(set(values)) == len(values), role
    for history in histories:
        assert len(set(history['stream_roles'].values())) == len(history['stream_roles'])
        assert len({history['sample_hashes'][role] for role in ['reference','cal_h','cal_g','mixture']}) == 4
    changes = audit_execution_sources(root,meta['sources_sha256'])
    report = json.loads((root/'document/report_manifest.json').read_text())
    assert report['report_generator_sha256'] == digest(root/'code/rate_estimation_report.py'), \
        'Current report generator does not match active report manifest'
    assert report['experiment_sources_sha256'] == meta['sources_sha256']
    for name, expected in report['input_sha256'].items():
        assert digest(output/name) == expected, ('Report input changed',name)
    historical = json.loads((root/'document/provenance_history/report_manifest_before_review.json').read_text())
    assert digest(root/'document/provenance_history/rate_estimation_report.py.executed.txt') == historical['report_generator_sha256']
    latex = root/'document/Week5_Main_Report_LaTeX'
    latex_meta = json.loads((latex/'provenance.json').read_text())
    assert latex_meta['source_data_sha256'] == digest(output/'report_data.json')
    assert latex_meta['source_raw_csv_sha256'] == digest(output/'rate_estimates.csv')
    for figure in latex_meta['figures']:
        assert digest(latex/'images'/figure['name']) == figure['sha256']
        assert digest(root/'visualization/figures'/figure['name']) == figure['sha256']
    checks = dict(status='passed',rows=len(rows),summaries=len(summaries),histories=len(histories),
        failures_retained=True,summary_recomputed=True,all_rate_cells_present=True,
        independent_stream_hashes_checked=True,
        execution_source_hashes_match=not changes,documented_source_changes=changes,
        execution_calculation_sources_verified=True,report_generator_hash_matches_current_manifest=True,
        latex_data_and_figure_hashes_verified=True,
        floating_point_tolerances={'mean_output_ci_endpoints_atol':1e-10,'other_statistics_atol':1e-12,'rtol':0},
        package_integrity=audit_package(root),
        environment={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,
                     'platform':platform.platform()})
    (output/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'visualization/rate_estimation')
    validate(parser.parse_args().output_dir)
