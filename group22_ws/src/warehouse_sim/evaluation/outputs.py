# Output-path guard for the evaluation drivers (validation tooling only).
#
# The protected folder is this evaluation/ folder (scripts, scenarios and the
# retained results). Every supported driver
# resolves its output argument(s) with output_path() before any simulator work
# and opens output files with open_output(), which checks again; run_trial.sh
# runs `outputs.py OUT_DIR DRIVER [ARGS...]` before it starts a launch.
#
# A path is rejected if it resolves inside this folder: absolute or relative
# (to the current directory), after normalising '..' and resolving symlinks in
# every existing component (os.path.realpath; a dangling symlink is followed
# to its target). Reading scenarios is unaffected. This protects the folder from
# these drivers' own output arguments; it is not a sandbox for
# arbitrary programs (another script, a hard link or a race can still write
# there), and drivers not listed in DRIVER_OUTPUTS get only the OUT_DIR check.
import os
import sys

PROTECTED = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))

# Driver file name -> indices (into the driver's own arguments) of its output
# paths: a file, or a directory it writes into.
DRIVER_OUTPUTS = {
    'capture.py': (1,),             # PLAN.json FRAMES_DIR
    'discovery_trial.py': (1,),     # SCENARIO.json OUT.json
    'live_check.py': (0,),          # OUT_DIR [EXPECTED_THRESHOLD]
    'rec.py': (1,),                 # DURATION OUT_DIR
    'shadow_trial.py': (1,),        # SCENARIO OUT.json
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


def output_path(path):
    """Return the absolute, resolved output path, or exit 2 if it is protected."""
    if not isinstance(path, str) or not path:
        raise ProtectedOutputError(f'missing output path: {path!r}')
    if inside_protected(path):
        raise ProtectedOutputError(
            f'output {path!r} resolves to {os.path.realpath(path)}, inside the protected '
            f'evaluation folder {PROTECTED}; write outputs elsewhere')
    return os.path.realpath(path)


def open_output(path, mode='w'):
    """Open an output file after checking it again (it may have changed since startup)."""
    return open(output_path(path), mode, encoding=None if 'b' in mode else 'utf-8')


def check_trial(out_dir, driver, args):
    """Return a list of problems for run_trial.sh, before anything is launched."""
    problems = []
    if inside_protected(out_dir):
        problems.append(f'OUT_DIR {out_dir} resolves inside the evaluation folder {PROTECTED}')
    for leaf in ('trial.txt', 'launch.log', 'launch.sid', 'step.sid'):
        path = os.path.join(out_dir, leaf)
        if inside_protected(path):
            problems.append(f'wrapper output {path} resolves inside the evaluation folder '
                            f'{PROTECTED}')
    name = os.path.basename(driver)
    indices = DRIVER_OUTPUTS.get(name)
    if indices is None:
        print(f'outputs: {name} is not a supported driver; only OUT_DIR is checked',
              file=sys.stderr)
    for i, arg in enumerate(args):
        if indices is not None and i in indices:
            if inside_protected(arg):
                problems.append(f'{name} output {arg!r} resolves inside the evaluation folder '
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
