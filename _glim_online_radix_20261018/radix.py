"""Exact count maps with shared compressed binary paths and online COW.

Keys have fixed width. A compressed label is checked, never treated as don't-care.
Each map root owns one reference; each distinct node owns its child references.
No corpus, model, or old experiment is loaded by this module.
"""
class Pool:
    def __init__(self, width):
        if not 1 <= width <= 64:
            raise ValueError('width')
        self.width = width
        self.nodes = [None]
        self.refs = [0]
        self.free = []
        self.index = {}
        self.created = self.reused = self.reclaimed = 0

    def retain(self, node):
        if node:
            self.refs[node] += 1
        return node

    def release(self, node):
        if not node:
            return
        self.refs[node] -= 1
        if self.refs[node] < 0:
            raise AssertionError('negative reference')
        if self.refs[node]:
            return
        value = self.nodes[node]
        del self.index[value]
        self.nodes[node] = None
        self.free.append(node)
        self.reclaimed += 1
        self.release(value[2])
        self.release(value[3])

    def make(self, length, label, low, high, count):
        # Internal nodes have two nonempty children. Leaves carry integer counts.
        if length < 0 or label < 0 or label >= 1 << length:
            raise AssertionError('invalid label')
        if bool(low) != bool(high) or (low and count) or (not low and count <= 0):
            raise AssertionError('invalid node')
        value = (length, label, low, high, count)
        old = self.index.get(value)
        if old is not None:
            self.reused += 1
            return self.retain(old)
        if self.free:
            node = self.free.pop()
            self.nodes[node] = value
            self.refs[node] = 1
        else:
            node = len(self.nodes)
            self.nodes.append(value)
            self.refs.append(1)
        self.index[value] = node
        self.retain(low)
        self.retain(high)
        self.created += 1
        return node

    def add(self, root, key, amount=1):
        if not 0 <= key < 1 << self.width or amount <= 0:
            raise ValueError('key or positive increment')
        return self._add(root, key, self.width, amount)

    def _add(self, root, key, remaining, amount):
        if not root:
            return self.make(remaining, key, 0, 0, amount)
        length, label, low, high, count = self.nodes[root]
        if length > remaining:
            raise AssertionError('node exceeds path')
        leading = key >> (remaining - length)
        difference = leading ^ label
        if difference:
            common = length - difference.bit_length()
            suffix_length = length - common - 1
            old_bit = (label >> suffix_length) & 1
            old_tail = self.make(suffix_length, label & ((1 << suffix_length)-1), low, high, count)
            new_length = remaining - common - 1
            new_tail = self.make(new_length, key & ((1 << new_length)-1), 0, 0, amount)
            prefix = label >> (length - common)
            result = self.make(common, prefix, old_tail if old_bit == 0 else new_tail,
                               new_tail if old_bit == 0 else old_tail, 0)
            self.release(old_tail)
            self.release(new_tail)
            return result
        rest = remaining - length
        if not low:
            if rest != 0:
                raise AssertionError('leaf must consume key')
            return self.make(length, label, 0, 0, count + amount)
        if rest <= 0:
            raise AssertionError('missing branch bit')
        direction = (key >> (rest - 1)) & 1
        updated = self._add(high if direction else low,
                            key & ((1 << (rest - 1))-1), rest-1, amount)
        result = self.make(length, label, low if direction else updated,
                           updated if direction else high, 0)
        self.release(updated)
        return result

    def get(self, root, key, default=0):
        if not 0 <= key < 1 << self.width:
            raise ValueError('key')
        remaining = self.width
        while root:
            length, label, low, high, count = self.nodes[root]
            if key >> (remaining-length) != label:
                return default
            remaining -= length
            key &= (1 << remaining)-1
            if not low:
                if remaining:
                    raise AssertionError('leaf depth')
                return count
            remaining -= 1
            root = high if (key >> remaining) & 1 else low
            key &= (1 << remaining)-1
        return default

    def items(self, root):
        def walk(node, prefix, used):
            if not node:
                return
            length, label, low, high, count = self.nodes[node]
            prefix = (prefix << length) | label
            used += length
            if not low:
                if used != self.width:
                    raise AssertionError('leaf depth')
                yield prefix, count
            else:
                yield from walk(low, prefix << 1, used+1)
                yield from walk(high, (prefix << 1)|1, used+1)
        return walk(root, 0, 0)

    def audit_references(self, roots):
        expected = [0] * len(self.nodes)
        reachable = set()
        stack = list(roots)
        for root in stack:
            expected[root] += bool(root)
        while stack:
            node = stack.pop()
            if not node or node in reachable:
                continue
            reachable.add(node)
            value = self.nodes[node]
            if value is None or self.index.get(value) != node:
                raise AssertionError('pool identity')
            for child in value[2:4]:
                if child:
                    expected[child] += 1
                    stack.append(child)
        if expected != self.refs or reachable != set(self.index.values()):
            raise AssertionError('reference accounting / orphan')
        if set(self.free) != {i for i in range(1,len(self.nodes)) if self.nodes[i] is None}:
            raise AssertionError('free slots')
        return len(reachable)

class CountMap:
    def __init__(self, pool):
        self.pool, self.root, self.total = pool, 0, 0

    def increment(self, key, amount=1):
        updated = self.pool.add(self.root, key, amount)
        self.pool.release(self.root)
        self.root = updated
        self.total += amount

    def clone(self):
        result = CountMap(self.pool)
        result.root = self.pool.retain(self.root)
        result.total = self.total
        return result

    def get(self, key, default=0):
        return self.pool.get(self.root, key, default)

    def items(self):
        return self.pool.items(self.root)

    def close(self):
        self.pool.release(self.root)
        self.root = 0
        self.total = 0
