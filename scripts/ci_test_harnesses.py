"""Resolve historical test targets in current and pre-consolidation exports."""

import json
from pathlib import Path
import tomllib


def select_test_names(names, module_prefix, selections):
    """Apply substring selections within a former target's namespace."""
    selected = [name for name in names
                if (not module_prefix or name.startswith(module_prefix))
                and any(selection in name.removeprefix(module_prefix or '') for selection in selections)]
    if not all(any(selection in name.removeprefix(module_prefix or '') for name in selected)
               for selection in selections):
        raise ValueError('every explicit filter must select a test')
    return selected


def resolve_test_target(target, manifest, package='jxl-encoder'):
    if package != 'jxl-encoder':
        return target, None
    package_manifest = Path(manifest).resolve().parent / package / 'Cargo.toml'
    data = tomllib.loads(package_manifest.read_text())
    if data['package'].get('autotests', True):
        return target, None
    mapping = json.loads(Path(__file__).with_name('ci-test-harnesses.json').read_text())
    if target not in mapping:
        return target, None
    harness = mapping[target]
    if harness not in {test['name'] for test in data.get('test', [])}:
        raise ValueError(f'unregistered harness {harness} for {target}')
    return harness, target + '::'


def remap_test_command(command):
    """Keep old mutation recipes working, including old source exports.

    Existing substring filters continue matching original function names. An
    unfiltered run receives module filters so it retains its original scope.
    Compile-only commands select the harness without libtest arguments.
    """
    command = list(command)
    if not command or command[0] != 'cargo' or '--test' not in command:
        return command
    manifest = command[command.index('--manifest-path') + 1] if '--manifest-path' in command else 'Cargo.toml'
    package = command[command.index('-p') + 1] if '-p' in command else 'jxl-encoder'
    subcommand = command[2] if command[1].startswith('+') else command[1]
    split = command.index('--') if '--' in command else len(command)
    before, after = command[:split], command[split + 1:]
    result, prefixes, seen = [], [], set()
    converted = True
    index = 0
    while index < len(before):
        if before[index] == '--test':
            target, prefix = resolve_test_target(before[index + 1], manifest, package)
            converted &= prefix is not None
            if prefix:
                prefixes.append(prefix)
            if target not in seen:
                result += ['--test', target]
                seen.add(target)
            index += 2
        else:
            result.append(before[index])
            index += 1
    if not converted or '--lib' in before or subcommand in {'clippy', 'check'} or '--no-run' in before:
        return result + (['--'] + after if split < len(command) else [])
    takes_value = {'--manifest-path', '-p', '--package', '--features', '--test', '--target',
                   '--profile', '--jobs', '-j', '--message-format', '--example', '--exclude'}
    index = command.index(subcommand) + 1
    filters = []
    while index < len(before):
        token = before[index]
        if token in takes_value:
            index += 2
            continue
        if not token.startswith('-'):
            filters.append(token)
        index += 1
    if not filters and not any(not token.startswith('-') for token in after):
        after = prefixes + after
    return result + (['--'] + after if after or split < len(command) else [])
