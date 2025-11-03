# Contributing to Hypertension ECG Detection

Thank you for your interest in contributing to this project! This document provides guidelines and instructions for contributing.

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in Issues
2. If not, create a new issue with:
   - Clear description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, etc.)

### Suggesting Features

1. Check existing issues for similar suggestions
2. Create a new issue with:
   - Clear description of the feature
   - Use case and motivation
   - Potential implementation approach (if you have ideas)

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Ensure code follows existing style
5. Test your changes
6. Commit with clear messages
7. Push to your fork (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/hypertension-ecg-detection.git
cd hypertension-ecg-detection

# Install dependencies
uv sync --dev

# Run tests
uv run pytest

# Run the pipeline
uv run python main.py
```

## Code Style

- Follow PEP 8 style guide
- Use type hints where possible
- Add docstrings to functions and classes
- Keep functions focused and small
- Write meaningful variable names

## Testing

- Add tests for new features
- Ensure all tests pass before submitting PR
- Test with both synthetic and real data if possible

## Documentation

- Update README.md if needed
- Add docstrings to new functions/classes
- Update code comments if logic changes

## Questions?

Feel free to open an issue for any questions or clarifications.

Thank you for contributing! 🎉

