# Inside vLLM

Blank out functions in the real vLLM, write them again yourself, and let vLLM's own tests check your work. Then find and
fix bugs that vLLM really had. No GPU needed.
Start with [V.1](../../src/content/chapters/vllm/one-request.mdx), or run:

```bash
python lab.py setup      # once: about 3.5 GB of downloads, into .work/
python lab.py            # all commands
```

You need Linux, Python 3.11 or newer, git and uv.

## For maintainers

| File | What it is |
|:--|:--|
| `track.toml` | The vLLM release, and for each stage the blanked functions, tests and hints |
| `lab.py` | The learner's tool |
| `bugs.toml`, `bugs.py`, `bugs/` | The real bugs: how to put them back, hints, tests, and the commands for them. Full of spoilers |
| `examples.py` | One small example per stage and per bug, with its texts. Runs inside the vLLM environment |
| `record.py` | Plays an example on vLLM's code or the learner's, safely |
| `viewer/` | The pictures, shared by the live view and the website |
| `answers/` | Our own short answers. They prove that a stage can be passed without vLLM's special cases |
| `verify.py` | Run this after every change to a stage, and before moving to a new vLLM release |

```bash
python verify.py              # every blank is caught, every answer passes, every bug is real, every figure is up to date
python verify.py --record     # record the website's figures again
python -m unittest discover -s tests
```
