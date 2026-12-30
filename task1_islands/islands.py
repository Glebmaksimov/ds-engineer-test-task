"""Task 1. Counting islands.

Map is an M x N matrix: 1 - island, 0 - ocean. Count the islands in the most
effective way. Full task text: TASK.md.

Cells are connected only horizontally and vertically: test case 2 shows that
diagonal neighbors form separate islands.

Approach: scan every cell; each unvisited land cell starts a new island, which is
then flooded with an iterative BFS. Every cell is visited once:
O(M * N) time, O(M * N) extra memory. Recursion is avoided because Python's
recursion limit breaks on large islands.

Input format (from the task), read from stdin:
    M N
    Matrix (M rows of N values, 0 or 1)

Run:
    python islands.py < input.txt    # prints the number of islands
    python islands.py                # no input piped: runs the task's test cases
"""

import sys
from collections import deque

NEIGHBOR_OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def count_islands(matrix: list[list[int]]) -> int:
    """Return the number of islands in the matrix. The input is not modified."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    visited = [[False] * cols for _ in range(rows)]
    islands = 0

    for row in range(rows):
        for col in range(cols):
            if matrix[row][col] != 1 or visited[row][col]:
                continue
            islands += 1
            visited[row][col] = True
            queue = deque([(row, col)])
            while queue:
                r, c = queue.popleft()
                for dr, dc in NEIGHBOR_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and matrix[nr][nc] == 1
                        and not visited[nr][nc]
                    ):
                        visited[nr][nc] = True
                        queue.append((nr, nc))

    return islands


def parse_input(text: str) -> list[list[int]]:
    """Parse the task's input format: "M N" followed by M rows of N values."""
    tokens = text.split()
    rows, cols = int(tokens[0]), int(tokens[1])
    values = [int(token) for token in tokens[2 : 2 + rows * cols]]
    if len(values) != rows * cols:
        raise ValueError(f"Expected {rows * cols} matrix values, got {len(values)}")
    return [values[row * cols : (row + 1) * cols] for row in range(rows)]


def run_test_cases() -> None:
    """Run the test cases from the task and print OK/FAIL for each."""
    # Test cases from the task: (matrix, expected output).
    test_cases = [
        (
            [
                [0, 1, 0],
                [0, 0, 0],
                [0, 1, 1],
            ],
            2,
        ),
        (
            [
                [0, 0, 0, 1],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
            ],
            3,
        ),
        (
            [
                [0, 0, 0, 1],
                [0, 0, 1, 1],
                [0, 1, 0, 1],
            ],
            2,
        ),
    ]

    for number, (matrix, expected) in enumerate(test_cases, start=1):
        result = count_islands(matrix)
        status = "OK" if result == expected else "FAIL"
        print(f"Test {number}: {status} (expected {expected}, got {result})")


def main() -> None:
    if sys.stdin.isatty():
        run_test_cases()
    else:
        print(count_islands(parse_input(sys.stdin.read())))


if __name__ == "__main__":
    main()
