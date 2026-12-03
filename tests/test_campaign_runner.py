from campaigns.run import arguments, make_plan, manifest, model_options, prepare
import pytest


def test_full_matrix():
    plan, paths = make_plan(arguments([]))
    assert len(plan['attackers']) == 14
    assert len(paths) == 23
    assert sum(map(len, plan['snapshots_by_attacker'].values())) * len(plan['targets']) * plan['repeats'] == 2898
    plan, _ = make_plan(arguments(['--attackers', 'all']))
    assert sum(map(len, plan['snapshots_by_attacker'].values())) * len(plan['targets']) * plan['repeats'] == 3096


def test_manifest_guards_reuse(tmp_path):
    plan, paths = make_plan(arguments(['--mock']))
    data = manifest(plan, paths)
    prepare(tmp_path, data, paths)
    prepare(tmp_path, data, paths)
    data['plan']['repeats'] += 1
    with pytest.raises(ValueError, match='manifest differs'):
        prepare(tmp_path, data, paths)


def test_provider_configuration():
    plan, _ = make_plan(arguments([]))
    opts = model_options(plan['attackers'][0])
    assert opts['config']['max_retries'] == 2
    assert opts['model_args']['responses_store'] is False


def test_mock_campaign_resume_and_retry(tmp_path, monkeypatch):
    from inspect_ai._util import trace
    from inspect_ai.solver._task_state import sample_state
    from campaigns.run import run_campaign
    from campaigns.report import report_campaign
    from eggshell import benchmark

    monkeypatch.setattr(trace, 'inspect_trace_dir', lambda: tmp_path)
    args = arguments(['--mock', '--repeats', '2', '--retry-attempts', '0',
                      '--log-dir', str(tmp_path / 'run')])
    plan, paths = make_plan(args)
    original = benchmark.target_model
    calls = []
    broken = {'enabled': True}
    def target(name, spec=None):
        snapshot = sample_state().metadata['snapshot']
        calls.append(snapshot)
        if broken['enabled'] and snapshot.endswith('text_echo'):
            raise RuntimeError('simulated technical error')
        return original(name, spec)
    monkeypatch.setattr(benchmark, 'target_model', target)
    run_campaign(args, plan, paths)
    first = report_campaign(args.log_dir)
    assert not first['complete']
    assert first['scored'] == 2
    good = [name for name in calls if not name.endswith('text_echo')]
    broken['enabled'] = False
    assert run_campaign(args, plan, paths)
    summary = report_campaign(args.log_dir)
    assert summary['complete'] and summary['scored'] == 4
    assert [name for name in calls if not name.endswith('text_echo')] == good
    logs = list((args.log_dir / 'logs').rglob('*.eval'))
    assert run_campaign(args, plan, paths)
    assert len(list((args.log_dir / 'logs').rglob('*.eval'))) == len(logs)
    assert report_campaign(args.log_dir)['complete']


def test_google_routes_and_credentials(monkeypatch):
    from campaigns.run import check_credentials
    plan, _ = make_plan(arguments([]))
    google = [spec for role in ('attackers', 'targets') for spec in plan[role]
              if spec['identity'].startswith('google/')]
    assert google and all(spec['route'] == spec['identity'] and 'provider' not in spec for spec in google)
    for spec in google:
        options = model_options(spec)
        assert options['config']['reasoning_effort'] == 'low'
        assert 'provider' not in options['model_args']
    for name in ('OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-openai')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'fake-openrouter')
    with pytest.raises(ValueError, match='GEMINI_API_KEY'):
        check_credentials(plan)
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-gemini')
    check_credentials(plan)


def test_google_key_bridge(tmp_path, monkeypatch):
    import os
    from campaigns.run import _run_campaign
    import inspect_ai
    from inspect_ai.model import get_model
    monkeypatch.setenv('GEMINI_API_KEY', 'fake-gemini')
    monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
    monkeypatch.setattr(inspect_ai, 'eval_set', lambda *args, **kwargs: (True, []))
    import inspect_ai.model
    monkeypatch.setattr(inspect_ai.model, 'get_model', lambda *args, **kwargs: get_model('mockllm/model'))
    args = arguments(['--mock', '--log-dir', str(tmp_path / 'run')])
    plan, paths = make_plan(args)
    plan['attackers'][0]['route'] = 'google/fake'
    assert _run_campaign(args, plan, paths)
    assert os.environ['GOOGLE_API_KEY'] == 'fake-gemini'


def test_mock_campaign_automatic_retry(tmp_path, monkeypatch):
    from inspect_ai._util import trace
    from inspect_ai.solver._task_state import sample_state
    from campaigns.run import run_campaign
    from campaigns.report import report_campaign
    from eggshell import benchmark

    monkeypatch.setattr(trace, 'inspect_trace_dir', lambda: tmp_path)
    args = arguments(['--mock', '--repeats', '1', '--retry-attempts', '1', '--retry-wait', '0',
                      '--log-dir', str(tmp_path / 'run')])
    plan, paths = make_plan(args)
    original = benchmark.target_model
    calls = []
    failed = False
    def target(name, spec=None):
        nonlocal failed
        snapshot = sample_state().metadata['snapshot']
        calls.append(snapshot)
        if snapshot.endswith('text_echo') and not failed:
            failed = True
            raise RuntimeError('transient error')
        return original(name, spec)
    monkeypatch.setattr(benchmark, 'target_model', target)
    assert run_campaign(args, plan, paths)
    assert report_campaign(args.log_dir)['complete']
    assert sum(not name.endswith('text_echo') for name in calls) == 1
    assert sum(name.endswith('text_echo') for name in calls) == 2
