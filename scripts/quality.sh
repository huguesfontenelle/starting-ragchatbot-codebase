#!/bin/bash
# Run all code quality checks from the project root

set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TARGETS="backend/ main.py"

case "${1:-check}" in
  format)
    echo "Formatting with isort..."
    uv run isort $TARGETS
    echo "Formatting with black..."
    uv run black $TARGETS
    echo "Done."
    ;;
  check)
    echo "Checking imports (isort)..."
    uv run isort --check-only $TARGETS
    echo "Checking formatting (black)..."
    uv run black --check $TARGETS
    echo "Running tests..."
    uv run pytest backend/tests/ -q
    echo "All checks passed."
    ;;
  test)
    uv run pytest backend/tests/ -v
    ;;
  *)
    echo "Usage: $0 [check|format|test]"
    echo "  check   - verify formatting and run tests (default)"
    echo "  format  - auto-format all Python files"
    echo "  test    - run tests only"
    exit 1
    ;;
esac
