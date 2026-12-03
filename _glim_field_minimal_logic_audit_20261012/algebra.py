from fractions import Fraction

class Basis:

    def __init__(self):
        self.rows = {}

    def add(self, vector):
        value = [Fraction(v) for v in vector]
        for pivot, row in sorted(self.rows.items()):
            factor = value[pivot]
            if factor:
                value = [a - factor * b for a, b in zip(value, row)]
        pivot = next((i for i, v in enumerate(value) if v), None)
        if pivot is None:
            return False
        factor = value[pivot]
        self.rows[pivot] = [v / factor for v in value]
        return True

def solve(matrix, vectors):
    n = len(matrix)
    k = len(vectors)
    a = [[Fraction(v) for v in row] + [Fraction.from_float(float(vector[r])) for vector in vectors] for r, row in enumerate(matrix)]
    for c in range(n):
        pivot = next((r for r in range(c, n) if a[r][c]))
        a[c], a[pivot] = (a[pivot], a[c])
        scale = a[c][c]
        a[c] = [v / scale for v in a[c]]
        for r in range(n):
            if r != c:
                scale = a[r][c]
                if scale:
                    a[r] = [v - scale * w for v, w in zip(a[r], a[c])]
    coefficients = [[a[c][n + i] for c in range(n)] for i in range(k)]
    for vector, weights in zip(vectors, coefficients):
        assert all((sum((Fraction(v) * w for v, w in zip(row, weights))) == Fraction.from_float(float(y)) for row, y in zip(matrix, vector)))
    return coefficients
