#!/usr/bin/env python3
"""Build and run one instrumented test filter with explicit retained profile identity."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from ci_test_harnesses import resolve_test_target, select_test_names

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('manifest', type=Path)
p.add_argument('output', type=Path)
p.add_argument('filter')
p.add_argument('--also-filter', action='append', default=[], help='additional explicit libtest substring selections')
p.add_argument('--test-target')
p.add_argument('--coverage-exclusions', type=Path, help='checksum-bound selective instrumentation manifest')
p.add_argument('--include-ignored', action='store_true',
               help='explicitly select the retained large-resource probes')
p.add_argument('--build-only', action='store_true',
               help='retain a compiled executable and source identity without running tests')
p.add_argument('--driver-only-coverage', action='store_true',
               help='instrument the integration driver, not production pixel kernels')
p.add_argument('--package', default='jxl-encoder', choices=['jxl-encoder', 'jxl-encoder-cli'])
p.add_argument('--features', default='__expert')
p.add_argument('--no-default-features', action='store_true')
p.add_argument('--source', action='append', default=[], type=Path,
               help='additional source file relative to the exported workspace')
a = p.parse_args()
# Former standalone targets retain their source paths and selection semantics
# after consolidation. Resolve them before choosing the instrumented crate.
module_prefix = None
if a.test_target:
    original_target = a.test_target
    a.test_target, module_prefix = resolve_test_target(a.test_target, a.manifest, a.package)
    if module_prefix:
        a.source.append(Path('jxl-encoder/tests') / (original_target + '.rs'))
a.output.mkdir(exist_ok=False)
root = a.manifest.resolve().parent
if (root / '.git').exists() or not (root.parent.parent / 'provenance.json').is_file():
    p.error('requires an owned mutable prepare_clean_source.py export')
# Wrapper-injected flags do not always invalidate Cargo's cached rlib. Force
# this owned package to rebuild before recording an instrumented executable.
os.utime(root / 'jxl-encoder/src/lib.rs', None)
if a.driver_only_coverage and not a.test_target:
    p.error('--driver-only-coverage requires an integration test target')
if a.test_target:
    key = '__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES'
    names = [] if a.driver_only_coverage else os.environ.get(key, '').split(',')
    for name in [a.test_target, a.test_target + '_tests']:
        if name not in names:
            names.append(name)
    os.environ[key] = ','.join(names)
    manifest = tomllib.loads((root / a.package / 'Cargo.toml').read_text())
    registered = next((t for t in manifest.get('test', []) if t['name'] == a.test_target), None)
    if registered and 'path' in registered:
        test_source = root / a.package / registered['path']
    else:
        test_source = root / a.package / 'tests' / (a.test_target + '.rs')
        if not test_source.is_file():
            test_source = root / a.package / 'tests' / a.test_target / 'main.rs'
    assert test_source.is_file(), 'missing selected Cargo test source: ' + str(test_source)
    os.utime(test_source, None)
command = ['cargo', 'test', '--locked', '--manifest-path', str(a.manifest),
           '-p', a.package, '--features', a.features, '--no-run', '--message-format=json']
if a.no_default_features:
    command.append('--no-default-features')
command += ['--test', a.test_target] if a.test_target else ['--lib']
with (a.output / 'build.jsonl').open('x') as out, (a.output / 'build.log').open('x') as err:
    subprocess.run(command, stdout=out, stderr=err, check=True)
artifacts = [json.loads(line) for line in (a.output / 'build.jsonl').read_text().splitlines()]
executables = [row['executable'] for row in artifacts if row.get('reason') == 'compiler-artifact'
               and row.get('target', {}).get('name') == (a.test_target or 'jxl_encoder') and row.get('executable')]
assert len(executables) == 1, executables
executable = Path(executables[0])
root = a.manifest.resolve().parent
exclusions = []
if a.coverage_exclusions:
    assert not a.driver_only_coverage
    exclusion = json.loads(a.coverage_exclusions.read_text())
    assert Path(exclusion['export_root']).resolve() == root
    for row in exclusion['files']:
        path = root / row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['after_sha256'], path
        a.source.append(Path(row['path']))
    exclusions = exclusion['excluded_functions']
    assert exclusions == ['jxl_encoder::vardct::patches::find_text_like_patches_with_min_peak']
    assert not a.output.resolve().is_relative_to(a.coverage_exclusions.parent.resolve())
    shutil.copytree(a.coverage_exclusions.parent, a.output / 'coverage-exclusions')
sources = root / 'jxl-encoder/src/modular'
source_rows = []
source_paths = list(sources.glob('*.rs'))
for relative in a.source:
    if relative.is_absolute() or '..' in relative.parts or not (root / relative).is_file():
        p.error('required relative source file missing: ' + str(relative))
    source_paths.append(root / relative)
if a.test_target:
    source_paths += [test_source]
    source_paths += list((root / 'jxl-encoder/tests/support').glob('*.rs'))
for source in sorted(source_paths):
    dest = a.output / 'source' / source.relative_to(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == digest
    source_rows.append(dict(path=str(source.relative_to(root)), sha256=digest))
# Retain executable subprocesses built with CLI integration tests as separate
# identities. Their coverage is not silently merged into the parent test.
subprocess_objects = []
for artifact in artifacts:
    other = artifact.get('executable')
    if not other or Path(other) == executable:
        continue
    original = Path(other)
    target = a.output / ('subprocess-' + original.name)
    shutil.copy2(original, target)
    subprocess_objects.append(dict(original=str(original), staged=str(target),
        sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
(a.output / 'subprocess-objects.json').write_text(json.dumps(subprocess_objects, indent=2))
retained = a.output / 'test-binary'
shutil.copy2(executable, retained)
digest = hashlib.sha256(retained.read_bytes()).hexdigest()
assert hashlib.sha256(executable.read_bytes()).hexdigest() == digest
# Verify the profiling runtime before spending time on the actual cells.
probe = (a.output / 'probe.profraw').resolve()
with (a.output / 'probe.log').open('x') as log:
    probe_filters = [module_prefix] if module_prefix else [a.filter, *a.also_filter]
    subprocess.run([str(executable), *probe_filters, '--list'] + (['--include-ignored'] if a.include_ignored else []),
                   env=dict(os.environ, LLVM_PROFILE_FILE=str(probe)),
                   stdout=log, stderr=subprocess.STDOUT, check=True)
assert probe.is_file(), 'test target has no profiling runtime; refresh the coverage crate list'
listed = [line.removesuffix(': test') for line in (a.output / 'probe.log').read_text().splitlines()
          if line.endswith(': test')]
listed = select_test_names(listed, module_prefix, [a.filter, *a.also_filter])
if a.build_only:
    assert re.search(r': test\n', (a.output / 'probe.log').read_text()), 'filter must name a test'
    identity = dict(command=command, executable=str(executable), binary_sha256=digest,
                    module_prefix=module_prefix, selected_tests=listed,
                    filter=a.filter, filters=[a.filter, *a.also_filter], include_ignored=a.include_ignored, pid=None, sources=source_rows, exit_code=None,
                    stage='built-unexecuted', profile_sha256=None,
                    coverage_scope=dict(instrumented_crates=os.environ.get(
                        '__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES','').split(','),
                        driver_only=a.driver_only_coverage, excluded_functions=exclusions))
    (a.output / 'identity.json').write_text(json.dumps(identity, indent=2))
    print('Built and retained unexecuted test: ' + a.filter, flush=True)
    sys.exit(0)
profile = (a.output / 'test.profraw').resolve()
env = dict(os.environ, LLVM_PROFILE_FILE=str(profile))
with (a.output / 'test.log').open('x') as log:
    child = subprocess.Popen([str(executable), *listed, '--exact', '--nocapture', '--test-threads=1'] +
                             (['--include-ignored'] if a.include_ignored else []),
                             env=env, stdout=log, stderr=subprocess.STDOUT)
    identity = dict(command=command, executable=str(executable), binary_sha256=digest,
                    module_prefix=module_prefix, selected_tests=listed,
                    filter=a.filter, filters=[a.filter, *a.also_filter], include_ignored=a.include_ignored, pid=child.pid, sources=source_rows,
                    coverage_scope=dict(instrumented_crates=os.environ.get(
                        '__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES','').split(','),
                        driver_only=a.driver_only_coverage, excluded_functions=exclusions))
    (a.output / 'identity.json').write_text(json.dumps(identity, indent=2))
    code = child.wait()
assert hashlib.sha256(executable.read_bytes()).hexdigest() == digest
identity.update(exit_code=code, working_directory=os.getcwd())
(a.output / 'identity.json').write_text(json.dumps(identity, indent=2))
assert profile.is_file(), 'completed test emitted no instrumentation profile'
identity.update(profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest())
(a.output / 'identity.json').write_text(json.dumps(identity, indent=2))
print('selected test filter ' + a.filter + ': rc=' + str(code), flush=True)
if code:
    sys.exit(code)
assert re.search(r'test result: ok\. [1-9][0-9]* passed', (a.output / 'test.log').read_text()), 'filter must execute tests'

rows = [dict(original=str(executable), staged=str(retained.resolve()), object=True, sha256=digest),
        dict(original=str(profile), staged=str(profile), object=False, sha256=identity['profile_sha256'])]
(a.output / 'originals.json').write_text(json.dumps(rows, indent=2))
