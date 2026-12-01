# Output-path guard for the evaluation drivers: outputs resolving inside evaluation/ are
# refused (exit 2); for the drivers in REPOSITORY_EXTERNAL, outputs resolving anywhere
# inside the source repository are refused too. It guards the drivers' own output
# arguments; it is not a sandbox.
import os
import sys

PROTECTED = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))


def _repository_root(start):
    """Nearest ancestor of start holding a '.git' entry (the source checkout), or None."""
    path = start
    while True:
        if os.path.lexists(os.path.join(path, '.git')):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent


# The source repository (physical path). Without a '.git' marker above this folder
# (an exported copy) the evaluation folder itself is the protected root.
REPOSITORY = _repository_root(PROTECTED) or PROTECTED
# Drivers whose outputs (and the wrapper's OUT_DIR) must lie outside the repository.
REPOSITORY_EXTERNAL = {'navigation_eval.py'}

# Driver file name -> indices (into the driver's own arguments) of its output
# paths: a file, or a directory it writes into.
DRIVER_OUTPUTS = {
    'capture.py': (1,),             # PLAN.json FRAMES_DIR
    'discovery_trial.py': (1,),     # SCENARIO.json OUT.json
    'live_check.py': (0,),          # OUT_DIR [EXPECTED_THRESHOLD]
    'navigation_eval.py': (1,),     # SCENARIO.json OUT_DIR (new directory)
    'rec.py': (1,),                 # DURATION OUT_DIR
    'shadow_trial.py': (2,),        # SCENARIOS.json TRIAL_ID OUT.json
    'spawn_acceptance.py': (1,),    # SESSION OUT.json
}


class ProtectedOutputError(SystemExit):
    """An output path resolves inside the evaluation folder (exit status 2)."""

    def __init__(self, message):
        print(f'outputs: {message}', file=sys.stderr)
        super().__init__(2)
        self.message = message


def inside_protected(path):
    resolved = os.path.realpath(path)
    return resolved == PROTECTED or resolved.startswith(PROTECTED + os.sep)


def inside_repository(path):
    resolved = os.path.realpath(path)
    return resolved == REPOSITORY or resolved.startswith(REPOSITORY + os.sep)


def output_path(path, external=False):
    """
    Return the absolute, resolved output path, or exit 2 if it is protected.

    external: the path must also resolve outside the whole source repository.
    """
    if not isinstance(path, str) or not path:
        raise ProtectedOutputError(f'missing output path: {path!r}')
    if inside_protected(path):
        raise ProtectedOutputError(
            f'output {path!r} resolves to {os.path.realpath(path)}, inside the protected '
            f'evaluation folder {PROTECTED}; write outputs elsewhere')
    if external and inside_repository(path):
        raise ProtectedOutputError(
            f'output {path!r} resolves to {os.path.realpath(path)}, inside the source '
            f'repository {REPOSITORY}; write the outputs of this evaluator outside it')
    return os.path.realpath(path)


def open_output(path, mode='w', external=False):
    """Open an output file after checking it again (it may have changed since startup)."""
    return open(output_path(path, external), mode, encoding=None if 'b' in mode else 'utf-8')


def driver_identity(driver):
    """
    Return (name, external) for a driver path, following symlinks.

    The driver that will actually run is the resolved file: a differently named
    symlink to a supported driver gets that driver's contract. A name that does
    not resolve to a supported driver keeps its own (historical) contract. The
    repository rule applies when either name is in REPOSITORY_EXTERNAL.
    """
    given = os.path.basename(driver)
    resolved = os.path.basename(os.path.realpath(driver))
    name = resolved if resolved in DRIVER_OUTPUTS else given
    return name, bool({given, resolved} & REPOSITORY_EXTERNAL)


def check_trial(out_dir, driver, args):
    """Return a list of problems for run_trial.sh, before anything is launched."""
    problems = []
    name, external = driver_identity(driver)
    if inside_protected(out_dir):
        problems.append(f'OUT_DIR {out_dir} resolves inside the evaluation folder {PROTECTED}')
    elif external and inside_repository(out_dir):
        problems.append(f'OUT_DIR {out_dir} resolves inside the source repository '
                        f'{REPOSITORY}; {name} outputs must be outside it')
    for leaf in ('trial.txt', 'launch.log', 'launch.sid', 'step.sid'):
        path = os.path.join(out_dir, leaf)
        if inside_protected(path):
            problems.append(f'wrapper output {path} resolves inside the evaluation folder '
                            f'{PROTECTED}')
        elif external and inside_repository(path):
            problems.append(f'wrapper output {path} resolves inside the source repository '
                            f'{REPOSITORY}')
    indices = DRIVER_OUTPUTS.get(name)
    if indices is None:
        print(f'outputs: {name} is not a supported driver; only OUT_DIR is checked',
              file=sys.stderr)
    for i, arg in enumerate(args):
        if indices is not None and i in indices:
            if inside_protected(arg):
                problems.append(f'{name} output {arg!r} resolves inside the evaluation folder '
                                f'({os.path.realpath(arg)})')
            elif external and inside_repository(arg):
                problems.append(f'{name} output {arg!r} resolves inside the source repository '
                                f'({os.path.realpath(arg)})')
        elif arg.endswith('.json') and not os.path.isfile(arg) and (
                indices is not None or not os.path.realpath(arg).startswith(
                    os.path.realpath(out_dir) + os.sep)):
            problems.append(f'input not found: {arg}')
    if indices is not None and len(args) <= max(indices):
        problems.append(f'{name} needs an output argument at position {max(indices) + 1}')
    return problems


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit('usage: outputs.py OUT_DIR DRIVER [DRIVER_ARGS...]')
    found = check_trial(sys.argv[1], sys.argv[2], sys.argv[3:])
    for problem in found:
        print(f'run_trial.sh: {problem}', file=sys.stderr)
    sys.exit(2 if found else 0)
