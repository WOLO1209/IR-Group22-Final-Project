import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys

import pytest
from ros_stand_ins import any_stand_ins_installed

# Evaluation trial tooling (evaluation/): the output-path guard (run_trial.sh,
# outputs.py, the supported drivers) and the live checker's threshold
# acceptance. Destructive cases run only against disposable copies of the
# evaluation folder, each holding a sentinel file; the real folder and its
# results are never an output here.
EVALUATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evaluation')
SENTINEL = b'{"retained": "sentinel"}\n'


def _load(name):
    loader = importlib.machinery.SourceFileLoader(name, os.path.join(EVALUATION, name + '.py'))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, EVALUATION)
    try:
        loader.exec_module(module)
    finally:
        sys.path.remove(EVALUATION)
    return module


@pytest.fixture
def fixture_tree(tmp_path):
    """Return a disposable copy of evaluation/ with sentinel result files."""
    root = tmp_path / 'evaluation'
    shutil.copytree(EVALUATION, root, ignore=shutil.ignore_patterns('__pycache__'))
    for rel in ('results/live/sentinel.json', 'results/frames/index.json'):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(SENTINEL)
    return root


def _digests(root):
    """Every path in the tree (directories too) with the SHA-256 of each file."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else 'dir' for p in sorted(root.rglob('*'))}


# --- run_trial.sh rejects before launching -------------------------------------

def _run_trial(root, out, driver, *args, cwd=None):
    overlay = root.parent / 'overlay.bash'  # every check below must fail before sourcing
    overlay.write_text('echo "overlay was sourced" >&2; return 1\n')
    env = dict(os.environ, R5_OVERLAY=str(overlay), R5_ROS_DOMAIN_ID='231')
    return subprocess.run(
        ['bash', str(root / 'run_trial.sh'), str(out), 'random_hazards:=false',
         driver, *map(str, args)],
        capture_output=True, text=True, cwd=cwd or root.parent, env=env, timeout=60)


def _wrapper_cases(root, tmp):
    sentinel = root / 'results' / 'live' / 'sentinel.json'
    plan = root / 'scenarios' / 's1_default_pose.json'
    alias = tmp / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    dangling = tmp / 'dangling.json'
    dangling.symlink_to(root / 'results' / 'live' / 'new.json')
    out = tmp / 'out'
    return {
        # The case found in review: an existing JSON outside OUT_DIR, which the
        # earlier wrapper took for an input, is a driver's output.
        'existing_json_as_output': (out, 'discovery_trial.py', [plan, sentinel], None),
        'relative': (out, 'spawn_acceptance.py', ['a', 'live/sentinel.json'], root / 'results'),
        'parent_traversal': (out, 'discovery_trial.py',
                             [plan, out / '..' / 'evaluation' / 'results' / 'live' /
                              'sentinel.json'], None),
        'symlink_alias': (out, 'spawn_acceptance.py',
                          ['a', alias / 'results/live/sentinel.json'], None),
        'dangling_symlink': (out, 'discovery_trial.py', [plan, dangling], None),
        'second_argument': (out, 'discovery_trial.py', [sentinel, sentinel], None),
        'directory_output': (out, 'capture.py', [sentinel, root / 'results' / 'frames'], None),
        'recorder_directory': (out, 'rec.py', ['20', alias / 'results'], None),
        'session_output': (out, 'spawn_acceptance.py', ['a', sentinel], None),
        'live_check_directory': (out, 'live_check.py', [root / 'results' / 'live'], None),
        'out_dir_via_alias': (alias / 'scratch', 'live_check.py', [tmp / 'elsewhere'], None),
        'navigation_directory': (out, 'navigation_eval.py',
                                 [root / 'scenarios' / 'navigation_eval_smoke.json',
                                  alias / 'results' / 'nav'], None),
    }


CASES = ['existing_json_as_output', 'relative', 'parent_traversal', 'symlink_alias',
         'dangling_symlink', 'second_argument', 'directory_output', 'recorder_directory',
         'session_output', 'live_check_directory', 'out_dir_via_alias', 'navigation_directory']


@pytest.mark.parametrize('case', CASES)
def test_wrapper_rejects_outputs_inside_the_evaluation_folder(fixture_tree, tmp_path, case):
    out, driver, args, cwd = _wrapper_cases(fixture_tree, tmp_path)[case]
    before = _digests(fixture_tree)
    result = _run_trial(fixture_tree, out, driver, *args, cwd=cwd)
    assert result.returncode == 2, result.stdout + result.stderr
    assert ('inside the evaluation folder' in result.stderr
            or 'outside the evaluation folder' in result.stderr)
    assert _digests(fixture_tree) == before
    assert (fixture_tree / 'results' / 'live' / 'sentinel.json').read_bytes() == SENTINEL
    assert not (fixture_tree / 'results' / 'live' / 'new.json').exists()
    assert not (tmp_path / 'out').exists(), 'nothing is created or launched'


@pytest.mark.parametrize('leaf', ['trial.txt', 'launch.log', 'launch.sid', 'step.sid'])
def test_wrapper_protects_derived_output_paths(fixture_tree, tmp_path, leaf):
    out = tmp_path / 'out'
    out.mkdir()
    sentinel = fixture_tree / 'results/live/sentinel.json'
    (out / leaf).symlink_to(sentinel)
    result = _run_trial(fixture_tree, out, 'discovery_trial.py',
                        fixture_tree / 'scenarios' / 's1_default_pose.json', out / 'valid.json')
    assert result.returncode == 2 and 'wrapper output' in result.stderr
    assert 'overlay was sourced' not in result.stderr
    assert sentinel.read_bytes() == SENTINEL


def test_binary_archive_writer_uses_exact_checked_path(fixture_tree, tmp_path):
    sentinel = fixture_tree / 'results/live/sentinel.json'
    link = tmp_path / 'frame.npz'
    link.symlink_to(tmp_path / 'alias')
    (tmp_path / 'alias.npz').symlink_to(sentinel)
    subprocess.run([
        sys.executable, '-B', '-c',
        'import sys, numpy; sys.path.insert(0, sys.argv[1]); import outputs\n'
        'with outputs.open_output(sys.argv[2], "wb") as stream:\n'
        '    numpy.savez_compressed(stream, images=[1])\n'
        'with numpy.load(sys.argv[2]) as data: assert data["images"].tolist() == [1]',
        str(fixture_tree), str(link)], check=True)
    assert sentinel.read_bytes() == SENTINEL


def test_wrapper_still_rejects_a_missing_input(fixture_tree, tmp_path):
    result = _run_trial(fixture_tree, tmp_path / 'out', 'discovery_trial.py',
                        tmp_path / 'absent.json', tmp_path / 'out' / 'log.json')
    assert result.returncode == 2 and 'input not found' in result.stderr


# --- outputs.py: the pre-launch check accepts legitimate trials ------------------

def _check(root, out, driver, *args, cwd=None):
    return subprocess.run(
        [sys.executable, str(root / 'outputs.py'), str(out), driver, *map(str, args)],
        capture_output=True, text=True, cwd=cwd or root.parent)


def test_scenarios_as_inputs_and_external_outputs_are_accepted(fixture_tree, tmp_path):
    plan = fixture_tree / 'scenarios' / 'threshold_capture.json'
    out = tmp_path / 'out'
    for driver, args in [
            ('discovery_trial.py', [plan, out / 'log.json']),
            ('capture.py', [plan, out / 'frames']),
            ('live_check.py', [out]),
            ('live_check.py', [out, '180']),
            ('rec.py', ['20', out]),
            ('spawn_acceptance.py', ['a', out / 'a.json']),
            ('navigation_eval.py', [fixture_tree / 'scenarios' / 'navigation_eval_smoke.json',
                                    out / 'capture'])]:
        result = _check(fixture_tree, out, driver, *args)
        assert result.returncode == 0, (driver, result.stderr)
    relative = _check(fixture_tree, 'out', 'discovery_trial.py',
                      'evaluation/scenarios/threshold_capture.json', 'out/log.json', cwd=tmp_path)
    assert relative.returncode == 0, relative.stderr


# --- navigation_eval.py: outputs outside the whole source repository -------------

@pytest.fixture
def repo_tree(tmp_path):
    """Return a disposable checkout: '.git' marker, evaluation/ copy, symlinked alias."""
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    root = repo / 'group22_ws' / 'src' / 'warehouse_sim' / 'evaluation'
    shutil.copytree(EVALUATION, root, ignore=shutil.ignore_patterns('__pycache__'))
    alias = tmp_path / 'alias'
    alias.symlink_to(repo, target_is_directory=True)
    return repo, root, alias


def _listing(repo):
    return sorted(str(p.relative_to(repo)) for p in repo.rglob('*')
                  if p.name != 'overlay.bash')


@pytest.mark.parametrize('case', ['out_dir_in_repository', 'out_dir_traversal',
                                  'out_dir_symlinked_parent', 'capture_in_repository',
                                  'capture_symlinked_parent'])
def test_wrapper_rejects_navigation_outputs_inside_the_repository(repo_tree, tmp_path, case):
    repo, root, alias = repo_tree
    scenario = root / 'scenarios' / 'navigation_eval_smoke.json'
    out = tmp_path / 'out'
    out_dir, capture = {
        'out_dir_in_repository': (repo / 'runs' / 'nav', tmp_path / 'elsewhere' / 'capture'),
        'out_dir_traversal': (tmp_path / 'x' / '..' / 'repo' / 'runs', out / 'capture'),
        'out_dir_symlinked_parent': (alias / 'runs', out / 'capture'),
        'capture_in_repository': (out, repo / 'group22_ws' / 'capture'),
        'capture_symlinked_parent': (out, alias / 'capture'),
    }[case]
    before = _listing(repo)
    result = _run_trial(root, out_dir, 'navigation_eval.py', scenario, capture)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'inside the source repository' in result.stderr
    assert 'overlay was sourced' not in result.stderr
    assert _listing(repo) == before, 'no wrapper log or directory is created'
    assert not out.exists() and not (tmp_path / 'elsewhere').exists()


def test_repository_rule_is_only_for_the_navigation_evaluator(repo_tree, tmp_path):
    repo, root, _ = repo_tree
    inside = repo / 'runs'
    shadow = _check(root, inside, 'shadow_trial.py', root / 'scenarios' / 'shadow_dev.json',
                    'dev_centred', inside / 'driver.json')
    assert shadow.returncode == 0, shadow.stderr  # the R6 output contract is unchanged
    navigation = _check(root, tmp_path / 'out', 'navigation_eval.py',
                        root / 'scenarios' / 'navigation_eval_smoke.json', tmp_path / 'out' / 'c')
    assert navigation.returncode == 0, navigation.stderr


def _navigation_links(root, tmp_path):
    """Differently named symlinks to the evaluator: direct, relative and chained."""
    tools = tmp_path / 'tools'
    tools.mkdir()
    direct = tools / 'nav_capture.py'
    direct.symlink_to(root / 'navigation_eval.py')
    relative = root.parent / 'run_navigation'  # inside the checkout, relative target
    relative.symlink_to(os.path.join('evaluation', 'navigation_eval.py'))
    chained = tools / 'live_check.py'  # a historical driver's name, resolving to the evaluator
    chained.symlink_to(direct)
    return {'direct': direct, 'relative': relative, 'chained': chained}


@pytest.mark.parametrize('link', ['direct', 'relative', 'chained'])
@pytest.mark.parametrize('where', ['out_dir', 'capture'])
def test_wrapper_recognises_the_evaluator_through_a_symlink(repo_tree, tmp_path, link, where):
    repo, root, _ = repo_tree
    driver = _navigation_links(root, tmp_path)[link]
    scenario = root / 'scenarios' / 'navigation_eval_smoke.json'
    out = tmp_path / 'out'
    out_dir, capture = (repo / 'runs', out / 'capture') if where == 'out_dir' else \
        (out, repo / 'group22_ws' / 'capture')
    before = _listing(repo)
    result = _run_trial(root, out_dir, str(driver), scenario, capture)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'inside the source repository' in result.stderr
    assert 'not a supported driver' not in result.stderr
    assert 'overlay was sourced' not in result.stderr
    assert _listing(repo) == before, 'no wrapper log or directory is created'
    assert not out.exists()


def test_symlinked_driver_identity_preserves_historical_contracts(repo_tree, tmp_path):
    repo, root, _ = repo_tree
    outputs = _load_copy(root)
    links = _navigation_links(root, tmp_path)
    assert outputs.driver_identity(str(links['chained'])) == ('navigation_eval.py', True)
    assert outputs.driver_identity(str(root / 'shadow_trial.py')) == ('shadow_trial.py', False)
    shadow = tmp_path / 'tools' / 'my_shadow.py'
    shadow.symlink_to(root / 'shadow_trial.py')
    assert outputs.driver_identity(str(shadow)) == ('shadow_trial.py', False)
    inside = repo / 'runs'  # R6 contract: outside evaluation/, the repository is allowed
    accepted = _check(root, inside, str(shadow), root / 'scenarios' / 'shadow_dev.json',
                      'dev_centred', inside / 'driver.json')
    assert accepted.returncode == 0, accepted.stderr
    refused = _check(root, inside, str(shadow), root / 'scenarios' / 'shadow_dev.json',
                     'dev_centred', root / 'results' / 'driver.json')
    assert refused.returncode == 2 and 'shadow_trial.py output' in refused.stderr
    probe = tmp_path / 'tools' / 'probe.py'  # not a driver: only OUT_DIR is checked
    probe.write_text('')
    unknown = _check(root, inside, str(probe), inside / 'x.json')
    assert unknown.returncode == 0 and 'not a supported driver' in unknown.stderr


def _load_copy(root):
    loader = importlib.machinery.SourceFileLoader('outputs_copy', str(root / 'outputs.py'))
    spec = importlib.util.spec_from_loader('outputs_copy', loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_unsupported_driver_is_reported_as_unchecked(fixture_tree, tmp_path):
    result = _check(fixture_tree, tmp_path / 'out', 'my_probe.py', tmp_path / 'out' / 'x.json')
    assert result.returncode == 0
    assert 'not a supported driver; only OUT_DIR is checked' in result.stderr


def test_every_driver_that_takes_an_output_is_listed():
    outputs = _load('outputs')
    takes_output = {name for name in os.listdir(EVALUATION) if name.endswith('.py') and any(
        marker in open(os.path.join(EVALUATION, name)).read()
        for marker in ("'w')", 'output_path(', 'savez'))}
    # score.py and shadow_summary.py are run by hand, outside run_trial.sh (evaluation/README.md).
    takes_output -= {'outputs.py', 'gzsim.py', 'score.py', 'check_rays.py', 'shadow_summary.py'}
    assert takes_output <= set(outputs.DRIVER_OUTPUTS), takes_output - set(outputs.DRIVER_OUTPUTS)
    for name in outputs.DRIVER_OUTPUTS:
        with open(os.path.join(EVALUATION, name)) as f:
            source = f.read()
        assert 'output_path(' in source, name


# --- each supported driver refuses its own output in the evaluation folder ----------

def _simulator_modules_available():
    try:
        return (importlib.util.find_spec('rclpy') is not None
                and importlib.util.find_spec('gz.transport13') is not None)
    except ModuleNotFoundError:
        return False


DRIVER_ARGS = {  # output = the sentinel; inputs are disposable copies too
    'capture.py': ['{sentinel}', '{root}/results/frames'],
    'discovery_trial.py': ['{sentinel}', '{sentinel}'],
    'live_check.py': ['{root}/results/live'],
    'rec.py': ['20', '{root}/results/live'],
    'spawn_acceptance.py': ['a', '{sentinel}'],
    'shadow_trial.py': ['{root}/scenarios/shadow_dev.json', 'dev_centred', '{sentinel}'],
    'navigation_eval.py': ['{root}/scenarios/navigation_eval_smoke.json', '{root}/results/live'],
}


@pytest.mark.skipif(any_stand_ins_installed() or not _simulator_modules_available(),
                    reason='the drivers import rclpy and gz.transport13')
@pytest.mark.parametrize('driver', sorted(DRIVER_ARGS))
def test_driver_refuses_an_output_inside_the_evaluation_folder(fixture_tree, driver):
    sentinel = fixture_tree / 'results' / 'live' / 'sentinel.json'
    args = [a.format(sentinel=sentinel, root=fixture_tree) for a in DRIVER_ARGS[driver]]
    before = _digests(fixture_tree)
    env = dict(os.environ, ROS_DOMAIN_ID='231', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               GZ_PARTITION='evaluation_tools_test', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(fixture_tree / driver), *args],
                            capture_output=True, text=True, timeout=60, env=env)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'inside the protected evaluation folder' in result.stderr
    assert _digests(fixture_tree) == before
    assert sentinel.read_bytes() == SENTINEL


def test_open_output_checks_again_at_open_time(fixture_tree, tmp_path):
    outputs = subprocess.run(
        [sys.executable, '-c',
         'import os, sys; sys.path.insert(0, sys.argv[1]); import outputs\n'
         'target = sys.argv[2]\n'
         'path = outputs.output_path(target)  # outside: accepted at startup\n'
         'os.symlink(sys.argv[3], target)  # later replaced by an alias into evaluation/\n'
         'outputs.open_output(target).write("x")',
         str(fixture_tree), str(tmp_path / 'late.json'),
         str(fixture_tree / 'results' / 'live' / 'sentinel.json')],
        capture_output=True, text=True)
    assert outputs.returncode == 2, outputs.stderr
    assert (fixture_tree / 'results' / 'live' / 'sentinel.json').read_bytes() == SENTINEL


# --- live_check.py: default-threshold acceptance ------------------------------------

def _observations(thresholds):
    return [{'threshold': t, 'regions': []} for t in thresholds]


def test_default_threshold_observations_pass():
    live_check = _load('live_check')
    assert live_check.DEFAULT_THRESHOLD == 155
    assert live_check.threshold_problems(_observations([155] * 5), 155) == []
    summary = {'cold': 1, 'one_region': 1, 'two_or_more': 1}
    assert live_check.accepted(summary, [], 0, 0)


def test_explicit_override_threshold_is_checked_exactly():
    live_check = _load('live_check')
    assert live_check.threshold_problems(_observations([180] * 3), 180) == []
    assert len(live_check.threshold_problems(_observations([180] * 3), 155)) == 3


@pytest.mark.parametrize('thresholds', [
    [180] * 5,                      # unexpected threshold throughout
    [155, 155, 180, 155],           # a mixture cannot pass
    [155, None],                    # missing value
    [155, True],                    # bool is not a threshold
    [155, 155.0],                   # nor is a float
    [],                             # no evidence at all
])
def test_unexpected_or_missing_threshold_fails(thresholds):
    live_check = _load('live_check')
    problems = live_check.threshold_problems(_observations(thresholds), 155)
    assert problems
    summary = {'cold': 1, 'one_region': 1, 'two_or_more': 1}
    assert not live_check.accepted(summary, problems, 0, 0)


def test_observation_without_a_threshold_field_fails():
    live_check = _load('live_check')
    assert live_check.threshold_problems([{'regions': []}], 155)


@pytest.mark.parametrize('argv, expected', [(['OUT'], 155), (['OUT', '180'], 180),
                                            (['OUT', '0'], 0), (['OUT', '254'], 254)])
def test_expected_threshold_argument(tmp_path, argv, expected):
    live_check = _load('live_check')
    out, threshold = live_check.parse_args([str(tmp_path / argv[0]), *argv[1:]])
    assert threshold == expected and out == os.path.realpath(tmp_path / 'OUT')


@pytest.mark.parametrize('bad', ['255', '-1', '155.0', 'abc', '+155', ''])
def test_malformed_expected_threshold_is_a_usage_error(tmp_path, bad):
    live_check = _load('live_check')
    with pytest.raises(SystemExit) as error:
        live_check.parse_args([str(tmp_path / 'OUT'), bad])
    assert error.value.code == 2
