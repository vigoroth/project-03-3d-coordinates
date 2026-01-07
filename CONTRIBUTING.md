# Contributing to 3D Coordinate Systems & Pinhole Camera Models

Thank you for your interest in contributing! This document provides guidelines for contributing to this educational project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Code Style](#code-style)
- [Testing Requirements](#testing-requirements)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)

## Code of Conduct

This is an educational project. Be respectful, constructive, and helpful in all interactions.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Python version and environment details
- Minimal code example if applicable

### Suggesting Enhancements

Enhancement suggestions are welcome! Please create an issue describing:
- The enhancement and its motivation
- Use cases and examples
- Potential implementation approach

### Submitting Code

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature-name`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Commit with descriptive messages
7. Push to your fork
8. Create a Pull Request

## Development Setup

### Installation

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/project-03-3d-coordinates.git
cd project-03-3d-coordinates

# Install dependencies
pip install -r requirements.txt

# Run tests to verify setup
pytest tests/ -v
```

### Project Structure

```
project-03-3d-coordinates/
├── src/                    # Source code
│   ├── coordinate_systems.py
│   ├── camera_model.py
│   ├── projection.py
│   ├── visualizer.py
│   ├── calibration.py
│   └── main.py
├── tests/                  # Test suite
│   ├── conftest.py
│   ├── test_coordinate_systems.py
│   ├── test_projection.py
│   └── test_camera_model.py
├── data/                   # Sample data
│   ├── calibration/
│   └── scenes/
└── notebooks/              # Jupyter notebooks
```

## Code Style

### Python Style Guide

- **Formatter**: Black (line length 100)
- **Linter**: Flake8
- **Type Checker**: mypy (optional but recommended)

Run formatters before committing:

```bash
# Format code
black src/ tests/ --line-length 100

# Check style
flake8 src/ tests/ --max-line-length 100

# Type checking
mypy src/
```

### Naming Conventions

- **Functions**: `snake_case`
- **Classes**: `PascalCase`
- **Constants**: `UPPER_SNAKE_CASE`
- **Private**: Prefix with `_`

### Documentation Style

Use Google-style docstrings:

```python
def function_name(arg1: type, arg2: type) -> return_type:
    """
    Brief description.

    Longer description if needed.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2

    Returns:
        Description of return value

    Examples:
        >>> function_name(1, 2)
        3
    """
    pass
```

## Testing Requirements

### Minimum Requirements

- All new features must have tests
- Test coverage must be ≥ 85%
- All tests must pass
- No regressions in existing tests

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=term --cov-report=html

# Run specific test file
pytest tests/test_coordinate_systems.py -v

# Run specific test
pytest tests/test_coordinate_systems.py::TestHomogeneousCoordinates::test_round_trip_conversion -v
```

### Writing Tests

- Use pytest framework
- Use fixtures from `conftest.py`
- Test edge cases and error conditions
- Include docstrings in test functions
- Use descriptive test names

Example:

```python
def test_rotation_matrix_preserves_length(sample_rotation_matrices):
    """Test that rotation matrices preserve vector length."""
    R = sample_rotation_matrices['rot_z_180']
    v = np.array([3, 4, 0])
    v_rotated = R @ v

    assert np.isclose(np.linalg.norm(v), np.linalg.norm(v_rotated))
```

## Documentation

### Code Comments

- Explain *why*, not *what*
- Use comments for complex algorithms
- Avoid obvious comments
- Update comments when code changes

### Docstrings

- All public functions/classes must have docstrings
- Include type hints in function signatures
- Provide examples in docstrings when helpful

### Notebooks

- Keep cells focused and well-documented
- Include markdown explanations
- Show visualizations where applicable
- Ensure notebooks run from top to bottom

## Pull Request Process

### Before Submitting

1. **Update your branch**:
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Run full test suite**:
   ```bash
   pytest tests/ -v --cov=src
   ```

3. **Check code style**:
   ```bash
   black src/ tests/ --check
   flake8 src/ tests/
   ```

4. **Update documentation** if needed

### PR Description

Include in your PR:
- **Summary**: What does this PR do?
- **Motivation**: Why is this change needed?
- **Changes**: List of key changes
- **Testing**: How was this tested?
- **Screenshots**: If applicable (for visualizations)

### Review Process

- Maintain professional and constructive communication
- Address all reviewer comments
- Update PR based on feedback
- Squash commits if requested

### After Merge

Your contribution will be acknowledged in:
- Project contributors list
- Release notes (if applicable)

## Questions?

If you have questions about contributing:
- Check existing issues and PRs
- Create a new issue with the "question" label
- Be specific and provide context

## License

By contributing, you agree that your contributions will be licensed under the same MIT License that covers this project.

---

Thank you for contributing to this educational project!
