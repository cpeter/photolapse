# Contributing to Photolapse AI

Thanks for your interest in contributing! We welcome bug reports, feature
requests, and pull requests.

## Getting started

1. Fork the repo and create a feature branch
2. Set up a virtualenv and install requirements
3. Run the app locally and verify changes

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./run.sh
```

For the CLI:

```
python cli_photolapse.py -i /path/to/images -o out.mp4
```

## Guidelines

- Keep PRs focused and small where possible
- Add or update documentation (README) for user-visible changes
- Match existing code style; prefer small, clear functions over complex flows

## Reporting issues

Please include:
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version)

## Code of Conduct

This project follows the Contributor Covenant. See `CODE_OF_CONDUCT.md`.

