import json
import subprocess
import tempfile
import unittest
from pathlib import Path
import batch_file_check as b


def read(name):
    return Path('samples', name).read_text(encoding='utf-8')


def codes(findings):
    return [f['check_id'] for f in findings]


def line(obj):
    return json.dumps(obj) + '\n'


def request(cid='request-1', url='/v1/responses'):
    return dict(custom_id=cid, method='POST', url=url, body=dict(model='demo', input='blue'))


def arequest(cid='request-1'):
    return dict(custom_id=cid, params=dict(model='demo', max_tokens=64, messages=['blue']))


class BatchTests(unittest.TestCase):
    def test_anthropic_custom_id_regex(self):
        for cid in ('my-first-request', 'a' * 64):
            self.assertTrue(b.is_valid_anthropic_custom_id(cid))
        for cid in ('a' * 65, 'req.1', 'req 1', '', 'Ünï', 'abc\n', 123):
            self.assertFalse(b.is_valid_anthropic_custom_id(cid))
            self.assertIn('custom-id', codes(b.check_anthropic_input_data({'requests': [arequest(cid)]}, 'f')))

    def test_openai_valid_and_mutations(self):
        self.assertEqual([], b.check_openai_input_text(read('openai-valid.jsonl'), 'f'))
        one = request(); two = request('request-2')
        for change, expected in [({'custom_id': 'request-1'}, 'duplicate-custom-id'), ({'url': '/v1/embeddings'}, 'mixed-url'), ({'url': '/v1/unknown'}, 'url'), ({'method': 'GET'}, 'method'), ({'body': {}}, 'model'), ({'body': []}, 'body-shape'), ({'custom_id': ''}, 'custom-id'), ({'extra': 1}, 'line-shape')]:
            self.assertIn(expected, codes(b.check_openai_input_text(line(one) + line(dict(two, **change)), 'f')))
        two['body']['model'] = 'other'
        self.assertIn('mixed-model', codes(b.check_openai_input_text(line(one) + line(two), 'f')))
        self.assertIn('blank-line', codes(b.check_openai_input_text(line(one) + '\n', 'f')))
        self.assertIn('line-shape', codes(b.check_openai_input_text('{}\n[]\n', 'f')))

    def test_openai_strict_parsing(self):
        for text in ('{', '{"a":NaN}', '{"a":1,"a":2}', '\ufeff{}', '[' * 1500, '[' * 1500 + '0' + ']' * 1500):
            self.assertIn('json-parse', codes(b.check_openai_input_text(text, 'f')))
        deep = '[' * 1500
        self.assertIn('json-parse', codes(b.check_anthropic_input_text(deep, 'f')))
        self.assertIn('json-parse', codes(b.reconcile_openai(deep, 'i', [('o', deep)])[0]))
        self.assertIn('json-parse', codes(b.reconcile_anthropic(deep, 'i', deep, 'o')[0]))
        obj = request(); obj['body']['input'] = 'a\u2028b\u2029c'
        self.assertEqual([], b.check_openai_input_text(json.dumps(obj, ensure_ascii=False) + '\r\n', 'f'))
        for field in ('custom_id', 'url', 'model'):
            obj = request()
            if field == 'model': obj['body'][field] = []
            else: obj[field] = {}
            self.assertTrue(b.check_openai_input_text(line(obj), 'f'))
        self.assertEqual([''], b.split_jsonl_lines('\n'))

    def test_openai_request_and_embedding_counts_and_bytes(self):
        text = ''.join(line(request(str(i))) for i in range(50000))
        self.assertNotIn('request-count', codes(b.check_openai_input_text(text, 'f')))
        count_finding = b.check_openai_input_text(text + line(request('extra')), 'f')[-1]
        self.assertEqual(('request-count', 'error', 'file'), (count_finding['check_id'], count_finding['severity'], count_finding['location']))
        items = []
        for i, n in enumerate((20000, 20000, 10000)):
            obj = request(str(i), '/v1/embeddings'); obj['body']['input'] = ['x'] * n; items.append(obj)
        self.assertNotIn('embedding-input-count', codes(b.check_openai_input_text(''.join(map(line, items)), 'f')))
        string_item = request('string', '/v1/embeddings')
        self.assertIn('embedding-input-count', codes(b.check_openai_input_text(''.join(map(line, items)) + line(string_item), 'f')))
        items[-1]['body']['input'].append('x')
        count_finding = b.check_openai_input_text(''.join(map(line, items)), 'f')[-1]
        self.assertEqual(('embedding-input-count', 'error', 'file'), (count_finding['check_id'], count_finding['severity'], count_finding['location']))
        nested_items = []
        for i, n in enumerate((25000, 25001)):
            obj = request(f'nested-{i}', '/v1/embeddings'); obj['body']['input'] = [[1, 2]] * n; nested_items.append(obj)
        self.assertIn('embedding-input-count', codes(b.check_openai_input_text(''.join(map(line, nested_items)), 'f')))
        flat_tokens = [dict(request(f'tok-{i}', '/v1/embeddings'), body={'model': 'demo-model', 'input': list(range(1000))}) for i in range(51)]
        self.assertEqual([], b.check_openai_input_text(''.join(map(line, flat_tokens)), 'f'))
        self.assertEqual(1, b.count_embedding_inputs([1, 2, 3]))
        self.assertEqual(2, b.count_embedding_inputs([[1, 2], [3, 4]]))
        self.assertEqual(0, b.count_embedding_inputs([]))
        self.assertEqual(2, b.count_embedding_inputs([True, False]))
        for size, severity in ((200000000, None), (200000001, 'warning'), (209715200, 'warning'), (209715201, 'error')):
            result = b.check_openai_byte_size(size, 'f')
            self.assertEqual(severity, result[0]['severity'] if result else None)

    def test_openai_moderation_and_stream(self):
        obj = request(url='/v1/moderations'); del obj['body']['input']
        self.assertIn('moderation-input', codes(b.check_openai_input_text(line(obj), 'f')))
        obj['body']['stream'] = True
        self.assertIn('stream-unsupported', codes(b.check_openai_input_text(line(obj), 'f')))
        default_mod = request('m1', url='/v1/moderations'); del default_mod['body']['model']
        explicit_mod = request('m2', url='/v1/moderations'); explicit_mod['body']['model'] = 'omni-moderation-latest'
        self.assertEqual([], b.check_openai_input_text(line(default_mod) + line(explicit_mod), 'f'))
        other_mod = request('m3', url='/v1/moderations'); other_mod['body']['model'] = 'text-moderation-latest'
        self.assertIn('mixed-model', codes(b.check_openai_input_text(line(default_mod) + line(other_mod), 'f')))
        bad_default = request('m4', url='/v1/moderations'); bad_default['body']['model'] = ''
        self.assertIn('model', codes(b.check_openai_input_text(line(bad_default), 'f')))
        csam_mod = request('m5', url='/v1/moderations'); csam_mod['body']['model'] = 'omni-moderation-csam-latest'
        self.assertIn('unsupported-model', codes(b.check_openai_input_text(line(csam_mod), 'f')))
        obj = request(); obj['body']['stream'] = True
        stream_finding = b.check_openai_input_text(line(obj), 'f')[0]
        self.assertEqual(('stream-warning', 'warning'), (stream_finding['check_id'], stream_finding['severity']))
        obj['body']['stream'] = False
        self.assertEqual([], b.check_openai_input_text(line(obj), 'f'))

    def test_openai_image_edit_default_model(self):
        def edit(cid, model=None):
            obj = request(cid, url='/v1/images/edits')
            obj['body'] = dict(prompt='a made-up edit', images=[{'image_url': 'https://example.invalid/a.png'}])
            if model is not None:
                obj['body']['model'] = model
            return obj
        self.assertEqual([], b.check_openai_input_text(line(edit('e1')), 'f'))
        self.assertEqual([], b.check_openai_input_text(line(edit('e1')) + line(edit('e2')), 'f'))
        self.assertEqual([], b.check_openai_input_text(line(edit('e1')) + line(edit('e2', b.DEFAULT_IMAGE_EDIT_MODEL)), 'f'))
        self.assertIn('mixed-model', codes(b.check_openai_input_text(line(edit('e1')) + line(edit('e2', 'gpt-image-2')), 'f')))
        self.assertIn('model', codes(b.check_openai_input_text(line(edit('e1', '')), 'f')))

    def test_openai_image_generation_still_needs_model(self):
        obj = request('g1', url='/v1/images/generations')
        obj['body'] = dict(prompt='a made-up picture')
        self.assertIn('model', codes(b.check_openai_input_text(line(obj), 'f')))
        obj['body']['model'] = 'gpt-image-2'
        self.assertEqual([], b.check_openai_input_text(line(obj), 'f'))

    def test_openai_multifile_isolation(self):
        result = self.run_cli('openai-input', 'samples/openai-valid.jsonl', 'samples/openai-isolation.jsonl')
        self.assertEqual(0, result.returncode)
        self.assertEqual('', result.stdout)
        self.assertEqual('', result.stderr)

    def test_anthropic_valid_and_mutations(self):
        self.assertEqual([], b.check_anthropic_input_text(read('anthropic-valid.json'), 'f'))
        for key, value, code in [('max_tokens', 0, 'max-tokens-zero'), ('max_tokens', -1, 'max-tokens'), ('max_tokens', True, 'max-tokens'), ('model', '', 'model'), ('messages', [], 'messages'), ('stream', True, 'refused-param'), ('speed', 'fast', 'refused-param'), ('fallbacks', [], 'refused-param')]:
            obj = arequest(); obj['params'][key] = value
            self.assertIn(code, codes(b.check_anthropic_input_data({'requests': [obj]}, 'f')))
        obj = arequest(); del obj['params']['max_tokens']; del obj['params']['model']
        self.assertTrue({'max-tokens', 'model'} <= set(codes(b.check_anthropic_input_data({'requests': [obj]}, 'f'))))
        obj = arequest(); obj['params']['stream'] = False
        self.assertEqual([], b.check_anthropic_input_data({'requests': [obj]}, 'f'))
        obj['params']['max_tokens'] = 0
        self.assertIn('cache pre-warming', b.check_anthropic_input_data({'requests': [obj]}, 'f')[0]['message'])
        for data in ([], {}, {'requests': []}, {'requests': [arequest()], 'extra': 1}):
            self.assertIn('root-shape', codes(b.check_anthropic_input_data(data, 'f')))
        for item in ({'custom_id': 'a'}, dict(arequest(), extra=1), []):
            self.assertIn('item-shape', codes(b.check_anthropic_input_data({'requests': [item]}, 'f')))
        self.assertIn('params-shape', codes(b.check_anthropic_input_data({'requests': [dict(custom_id='a', params=[])]}, 'f')))
        self.assertIn('duplicate-custom-id', codes(b.check_anthropic_input_data({'requests': [arequest(), arequest()]}, 'f')))
        for text in ('{', '{"requests":[],"requests":[]}'):
            self.assertIn('json-parse', codes(b.check_anthropic_input_text(text, 'f')))

    def test_anthropic_counts_and_bytes(self):
        requests = [arequest(str(i)) for i in range(100001)]
        self.assertNotIn('request-count', codes(b.check_anthropic_input_data({'requests': requests[:100000]}, 'f')))
        count_finding = b.check_anthropic_input_data({'requests': requests}, 'f')[0]
        self.assertEqual(('request-count', 'error', 'file'), (count_finding['check_id'], count_finding['severity'], count_finding['location']))
        for size, severity in ((256000000, None), (256000001, 'warning'), (268435456, 'warning'), (268435457, 'error')):
            result = b.check_anthropic_byte_size(size, 'f')
            self.assertEqual(severity, result[0]['severity'] if result else None)

    def test_openai_results_reconciliation(self):
        inp = read('openai-results-input.jsonl'); out = read('openai-output-valid.jsonl'); err = read('openai-errors-valid.jsonl')
        f, s = b.reconcile_openai(inp, 'i', [('o', out), ('e', err)])
        self.assertEqual({'input': 3, 'ok': 2, 'expired': 1, 'other_failed': 0, 'missing': 0}, s)
        self.assertEqual(['result-expired'], codes(f))
        self.assertEqual((f, s), b.reconcile_openai(inp, 'i', [('o', '\n'.join(reversed(out.strip().split('\n'))) + '\n'), ('e', err)]))
        self.assertIn('missing-result', codes(b.reconcile_openai(inp, 'i', [('o', out)])[0]))
        self.assertIn('unknown-custom-id', codes(b.reconcile_openai(inp, 'i', [('o', out + line({'custom_id': 'unknown'}))])[0]))
        self.assertIn('duplicate-custom-id', codes(b.reconcile_openai(inp, 'i', [('o', out + out)])[0]))
        for result, code in [({'error': {'code': 'other'}}, 'result-failed'), ({'response': {'status_code': 400}}, 'result-failed'), ({'error': None, 'response': None}, 'result-shape'), ({'error': None}, 'result-shape')]:
            result['custom_id'] = 'request-1'
            findings, summary = b.reconcile_openai(inp, 'i', [('o', line(result))])
            self.assertIn(code, codes(findings))
            self.assertEqual(1, summary['other_failed'])
            self.assertEqual('error' if code == 'result-shape' else 'warning', findings[0]['severity'])

    def test_anthropic_results_reconciliation(self):
        inp = read('anthropic-valid.json'); out = read('anthropic-results-valid.jsonl')
        f, s = b.reconcile_anthropic(inp, 'i', out, 'o')
        self.assertEqual([], f); self.assertEqual({'succeeded': 2, 'errored': 0, 'canceled': 0, 'expired': 0, 'missing': 0}, s)
        shuffled = '\n'.join(reversed(out.strip().split('\n'))) + '\n'
        self.assertEqual((f, s), b.reconcile_anthropic(inp, 'i', shuffled, 'o'))
        api_error = {'custom_id': 'my-first-request', 'result': {'type': 'errored', 'error': {'error': {'type': 'api_error'}}}}
        f, s = b.reconcile_anthropic(inp, 'i', line(api_error), 'o')
        self.assertEqual('result-errored', f[0]['check_id'])
        self.assertEqual('warning', f[0]['severity'])
        self.assertIn('api_error', f[0]['message'])
        self.assertNotIn('validation', f[0]['message'])
        self.assertEqual(1, s['errored'])
        api_error['result']['error']['error']['type'] = 'invalid_request_error'
        succeeded = {'custom_id': 'my-second-request', 'result': {'type': 'succeeded'}}
        f, s = b.reconcile_anthropic(inp, 'i', line(api_error) + line(succeeded), 'o')
        self.assertEqual({'succeeded': 1, 'errored': 1, 'canceled': 0, 'expired': 0, 'missing': 0}, s)
        self.assertEqual(['result-errored'], codes(f))
        self.assertEqual('warning', f[0]['severity'])
        self.assertIn('validation', f[0]['message'])
        for kind, code in [('errored', 'result-errored'), ('expired', 'result-expired'), ('canceled', 'result-canceled'), ('retry', 'result-type')]:
            obj = {'custom_id': 'my-first-request', 'result': {'type': kind, 'error': {'error': {'type': 'invalid_request_error'}}}}
            f, s = b.reconcile_anthropic(inp, 'i', line(obj), 'o')
            self.assertIn(code, codes(f)); self.assertEqual(1, s['missing'])
            if kind == 'errored': self.assertIn('validation', f[0]['message'])
        f, _ = b.reconcile_anthropic(inp, 'i', out + out + line({'custom_id': 'unknown', 'result': {'type': 'succeeded'}}), 'o')
        self.assertTrue({'duplicate-custom-id', 'unknown-custom-id'} <= set(codes(f)))

    def run_cli(self, *args):
        return subprocess.run(['python3', '-B', '-m', 'batch_file_check', *args], capture_output=True, text=True, check=False)

    def test_cli_samples_and_json_mode(self):
        cases = [('openai-input', ['samples/openai-valid.jsonl'], 0), ('openai-input', ['samples/openai-bad.jsonl'], 1), ('anthropic-input', ['samples/anthropic-valid.json'], 0), ('anthropic-input', ['samples/anthropic-bad.json'], 1), ('openai-results', ['samples/openai-results-input.jsonl', 'samples/openai-output-valid.jsonl', 'samples/openai-errors-valid.jsonl'], 0), ('openai-results', ['samples/openai-results-input.jsonl', 'samples/openai-output-bad.jsonl'], 1), ('anthropic-results', ['samples/anthropic-valid.json', 'samples/anthropic-results-valid.jsonl'], 0), ('anthropic-results', ['samples/anthropic-valid.json', 'samples/anthropic-results-bad.jsonl'], 1)]
        for command, paths, expected in cases:
            with self.subTest(command=command, paths=paths):
                result = self.run_cli(command, *paths); self.assertEqual(expected, result.returncode); self.assertEqual('', result.stderr)
                json_result = self.run_cli('--json', command, *paths)
                self.assertEqual(expected, json_result.returncode)
                self.assertEqual('', json_result.stderr)
                data = json.loads(json_result.stdout)
                self.assertEqual({'command', 'findings', 'counts', 'exit_code', 'files' if command.endswith('input') else 'summary'}, set(data))
                self.assertEqual(expected, data['exit_code'])
                self.assertEqual(command, data['command'])
                self.assertIsInstance(data['findings'], list)
                self.assertEqual({'errors', 'warnings'}, set(data['counts']))
                self.assertEqual(expected, int(data['counts']['errors'] > 0))
                for key in ('errors', 'warnings'):
                    self.assertIs(type(data['counts'][key]), int)
                    self.assertEqual(data['counts'][key], sum(f['severity'] == key[:-1] for f in data['findings']))
                for finding in data['findings']:
                    self.assertEqual({'file', 'location', 'check_id', 'severity', 'message'}, set(finding))
                    self.assertTrue(all(isinstance(value, str) for value in finding.values()))
                    self.assertIn(finding['severity'], ('error', 'warning'))
                if command.endswith('input'):
                    self.assertEqual(paths, data['files'])
                else:
                    keys = {'input', 'ok', 'expired', 'other_failed', 'missing'} if command == 'openai-results' else {'succeeded', 'errored', 'canceled', 'expired', 'missing'}
                    self.assertEqual(keys, set(data['summary']))
                    self.assertTrue(all(type(value) is int for value in data['summary'].values()))
        expected = {
            'openai-bad.jsonl': "samples/openai-bad.jsonl:2 duplicate-custom-id error: Duplicate custom_id 'request-1' (first seen at line 1)\nsamples/openai-bad.jsonl:2 method error: method must be 'POST', got 'GET'\nsamples/openai-bad.jsonl:2 mixed-url error: url '/v1/embeddings' does not match file endpoint '/v1/responses'\nsamples/openai-bad.jsonl:2 mixed-model error: body.model 'demo-model-b' does not match file model 'demo-model-a'\n",
            'anthropic-bad.json': "samples/anthropic-bad.json:0 custom-id error: custom_id 'req.1' must match ^[a-zA-Z0-9_-]{1,64}$ (ASCII)\nsamples/anthropic-bad.json:0 max-tokens-zero error: params.max_tokens=0 is not allowed: cache pre-warming is not supported in a batch\nsamples/anthropic-bad.json:0 refused-param error: params.stream=true is not supported in a batch\nsamples/anthropic-bad.json:0 refused-param error: params.speed is not supported in a batch\nsamples/anthropic-bad.json:0 refused-param error: params.fallbacks is not supported in a batch\n",
        }
        for filename, output in expected.items():
            command = 'openai-input' if filename.startswith('openai') else 'anthropic-input'
            self.assertEqual(output, self.run_cli(command, 'samples/' + filename).stdout)
        self.assertEqual("samples/openai-errors-valid.jsonl:1 result-expired warning: custom_id 'request-3' expired (batch_expired)\nsummary: input=3 ok=2 expired=1 other_failed=0 missing=0\n", self.run_cli('openai-results', 'samples/openai-results-input.jsonl', 'samples/openai-output-valid.jsonl', 'samples/openai-errors-valid.jsonl').stdout)
        self.assertEqual("samples/openai-output-bad.jsonl:2 unknown-custom-id error: custom_id 'request-9' is not present in samples/openai-results-input.jsonl\nsamples/openai-results-input.jsonl:2 missing-result error: Missing result for custom_id 'request-2'\nsamples/openai-results-input.jsonl:3 missing-result error: Missing result for custom_id 'request-3'\nsummary: input=3 ok=1 expired=0 other_failed=0 missing=2\n", self.run_cli('openai-results', 'samples/openai-results-input.jsonl', 'samples/openai-output-bad.jsonl').stdout)
        self.assertEqual("samples/anthropic-results-bad.jsonl:1 result-type error: result.type must be one of succeeded, errored, canceled, expired; got 'retry'\nsamples/anthropic-valid.json:1 missing-result error: Missing result for custom_id 'my-second-request'\nsummary: succeeded=0 errored=0 canceled=0 expired=0 missing=1\n", self.run_cli('anthropic-results', 'samples/anthropic-valid.json', 'samples/anthropic-results-bad.jsonl').stdout)
        self.assertEqual('', self.run_cli('openai-input', 'samples/openai-valid.jsonl').stdout)
        self.assertEqual('summary: succeeded=2 errored=0 canceled=0 expired=0 missing=0\n', self.run_cli('anthropic-results', 'samples/anthropic-valid.json', 'samples/anthropic-results-valid.jsonl').stdout)
        for prefix in ([], ['--json']):
            result = self.run_cli(*prefix, 'anthropic-results', 'samples/anthropic-valid.json', 'samples/anthropic-surrogate.jsonl')
            self.assertEqual(1, result.returncode)
            self.assertEqual('', result.stderr)
            self.assertIn('\\ud800', result.stdout)
            if prefix:
                self.assertEqual(1, json.loads(result.stdout)['exit_code'])
            result = self.run_cli(*prefix, 'openai-input', 'samples/openai-surrogate.jsonl')
            self.assertEqual(1, result.returncode)
            self.assertEqual('', result.stderr)
            self.assertIn('duplicate-custom-id', result.stdout)
            if prefix:
                self.assertEqual(1, json.loads(result.stdout)['counts']['errors'])

    def test_cli_exit_2_errors_and_missing_options(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_utf8 = Path(tmpdir) / 'invalid-utf8.jsonl'
            bad_utf8.write_bytes(b'\xff\xfe\n')
            cases = [[], ['bogus'], ['--bogus'], ['openai-input'], ['anthropic-input'], ['openai-results', 'x'], ['openai-results', 'x', 'x', 'x', 'x'], ['anthropic-results', 'x'], ['anthropic-results', 'x', 'x', 'x'], ['openai-input', '--json'], ['openai-input', 'samples/empty.jsonl'], ['openai-input', str(bad_utf8)], ['openai-input', 'missing'], ['openai-input', 'samples/'], ['openai-input', 'samples/openai-valid.jsonl', 'missing'], ['openai-results', 'samples/openai-valid.jsonl', 'samples/openai-valid.jsonl', 'samples/empty.jsonl']]
            for args in cases:
                with self.subTest(args=args):
                    result = self.run_cli(*args)
                    self.assertEqual(2, result.returncode); self.assertEqual('', result.stdout); self.assertTrue(result.stderr)


if __name__ == '__main__':
    unittest.main()
