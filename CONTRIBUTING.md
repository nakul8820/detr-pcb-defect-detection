# Contributing to DETR PCB Defect Detection

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- A clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Your environment (OS, Python version, PyTorch version)

### Suggesting Enhancements

For feature requests or enhancements:
- Open an issue describing the feature
- Explain why it would be useful
- Consider providing a proof of concept

### Pull Requests

1. **Fork the repository** and create your branch from `main`
   ```bash
   git checkout -b feature/amazing-feature
   ```

2. **Make your changes**
   - Write clean, readable code
   - Follow PEP 8 style guidelines
   - Add comments for complex logic

3. **Test your changes**
   - Ensure existing functionality works
   - Test with different configurations

4. **Commit your changes**
   ```bash
   git commit -m "Add amazing feature"
   ```

5. **Push to your fork**
   ```bash
   git push origin feature/amazing-feature
   ```

6. **Open a Pull Request**
   - Provide a clear description
   - Reference any related issues
   - Include before/after comparisons if applicable

## Code Style

- Follow PEP 8 guidelines
- Use meaningful variable names
- Add docstrings to functions and classes
- Keep functions focused and modular
- Maximum line length: 100 characters

## Development Setup

1. Clone your fork:
   ```bash
   git clone https://github.com/yourusername/detr-pcb-defect-detection.git
   cd detr-pcb-defect-detection
   ```

2. Create virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install in development mode:
   ```bash
   pip install -e .
   pip install -r requirements.txt
   ```

## Areas for Contribution

- **Documentation**: Improve README, add examples, create tutorials
- **Testing**: Add unit tests, integration tests
- **Features**: New augmentations, model architectures, training strategies
- **Optimization**: Performance improvements, memory efficiency
- **Bug Fixes**: Address open issues

## Questions?

Feel free to open an issue for any questions about contributing!

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on what's best for the project
