"""Historical mutation commands retain their targets, filters and compile modes."""

from pathlib import Path
import tempfile
import unittest

from ci_test_harnesses import remap_test_command, resolve_test_target, select_test_names


class HarnessCommands(unittest.TestCase):
    def setUp(self):
        scratch = Path.home() / 'tmp' / 'jxl-ci-harness-tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'Cargo.toml'
        self.manifest.write_text('[workspace]\n')
        package = self.root / 'jxl-encoder'
        package.mkdir()
        self.package_manifest = package / 'Cargo.toml'
        self.package_manifest.write_text(
            '[package]\nname = "jxl-encoder"\nautotests = false\n'
            '[[test]]\nname = "geometry_contracts"\n'
            '[[test]]\nname = "color_contracts"\n'
        )
        self.base = ['cargo', 'test', '--manifest-path', str(self.manifest), '-p', 'jxl-encoder']

    def test_unfiltered_run_preserves_former_module_scope(self):
        command = self.base + ['--test', 'frame_header_contract', '--', '--test-threads=1']
        self.assertEqual(remap_test_command(command), self.base + [
            '--test', 'geometry_contracts', '--', 'frame_header_contract::', '--test-threads=1'])

    def test_interior_function_substrings_are_preserved(self):
        command = self.base + ['--test', 'frame_header_contract', 'only_rgba', '--', '--nocapture']
        self.assertEqual(remap_test_command(command), self.base + [
            '--test', 'geometry_contracts', 'only_rgba', '--', '--nocapture'])

    def test_compile_only_selects_harness_without_runtime_filters(self):
        for mode in ['test', 'clippy']:
            command = [*self.base]
            command[1] = mode
            command += ['--test', 'squeeze_reference', '--test', 'squeeze_f32_routes']
            suffix = ['--no-run'] if mode == 'test' else ['--', '-D', 'warnings']
            self.assertEqual(remap_test_command(command + suffix),
                             command[:len(self.base)] + ['--test', 'geometry_contracts'] + suffix)

    def test_multiple_modules_keep_both_selections(self):
        command = self.base + ['--test', 'squeeze_reference', '--test', 'squeeze_f32_routes']
        self.assertEqual(remap_test_command(command), self.base + [
            '--test', 'geometry_contracts', '--', 'squeeze_reference::', 'squeeze_f32_routes::'])

    def test_legacy_exports_keep_their_original_targets(self):
        self.package_manifest.write_text('[package]\nname = "jxl-encoder"\n')
        command = self.base + ['--test', 'frame_header_contract']
        self.assertEqual(remap_test_command(command), command)
        self.assertEqual(resolve_test_target('frame_header_contract', self.manifest),
                         ('frame_header_contract', None))

    def test_cli_and_non_cargo_commands_are_unchanged(self):
        command = self.base[:-1] + ['jxl-encoder-cli', '--test', 'shifted_alpha']
        self.assertEqual(remap_test_command(command), command)
        command = ['python3', 'driver.py', '--test', 'frame_header_contract']
        self.assertEqual(remap_test_command(command), command)

    def test_missing_registry_entry_fails(self):
        self.package_manifest.write_text('[package]\nname = "jxl-encoder"\nautotests = false\n')
        with self.assertRaisesRegex(ValueError, 'unregistered harness'):
            resolve_test_target('frame_header_contract', self.manifest)

    def test_evidence_selects_interior_substrings_only_in_original_module(self):
        names = ['frame_header_contract::strict_interleaved_canvas',
                 'frame_header_contract::nested::other_control',
                 'source_color_contract::strict_interleaved_canvas']
        self.assertEqual(select_test_names(names, 'frame_header_contract::', ['interleaved']), names[:1])
        self.assertEqual(select_test_names(names, 'frame_header_contract::', ['']), names[:2])
        self.assertEqual(select_test_names(names, 'frame_header_contract::', ['nested::other']), names[1:2])

    def test_every_evidence_selection_must_match(self):
        with self.assertRaisesRegex(ValueError, 'every explicit filter'):
            select_test_names(['frame_header_contract::control'], 'frame_header_contract::', ['control', 'missing'])


if __name__ == '__main__':
    unittest.main()
