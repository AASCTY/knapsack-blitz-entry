from bisect import bisect_right
from heapq import nlargest
from itertools import islice
from math import gcd
from os import listdir


def capacity_dp(items, capacity, total_value):
    # Each field holds the best value for one capacity and a comparison bit.
    width = total_value.bit_length() + 1
    fields = capacity + 1
    mask = (1 << (width * fields)) - 1
    units = mask // ((1 << width) - 1)
    guard = 1 << (width - 1)
    guards = units * guard
    non_guards = mask ^ guards
    packed = 0
    for weight, value in items:
        candidate = ((packed + units * value) << (width * weight)) & mask
        greater = ((candidate | guards) - packed) & guards
        select = greater - (greater >> (width - 1))
        packed ^= (packed ^ candidate) & select
    return packed >> (width * capacity)


def value_dp(items, capacity, total_value):
    # Pack the minimum weight for each exact value into separate fields.
    # Even an unreachable weight plus one item stays below the guard bit.
    value_unit = gcd(*(value for _, value in items)) or 1
    total_value //= value_unit
    unreachable = capacity + 1
    width = (capacity + unreachable).bit_length() + 1
    mask = (1 << (width * (total_value + 1))) - 1
    units = mask // ((1 << width) - 1)
    guard = 1 << (width - 1)
    guards = units * guard
    lightest = (units - 1) * unreachable
    for weight, value in items:
        shift = width * (value // value_unit)
        # Fill the shifted-out low fields with a weight too large to use.
        low_fields = (1 << shift) - 1
        candidate = ((lightest + units * weight) << shift) & mask
        candidate |= low_fields ^ (guards & low_fields)
        heavier = ((lightest | guards) - candidate) & guards
        select = heavier - (heavier >> (width - 1))
        lightest ^= (lightest ^ candidate) & select

    # A guard bit is clear exactly when that field's weight fits.
    feasible = guards ^ (((lightest | guards) - units * unreachable) & guards)
    return ((feasible.bit_length() - 1) // width) * value_unit


def frontier(items, capacity):
    points = [(0, 0)]
    for weight, value in items:
        shifted = [(w + weight, v + value) for w, v in points
                   if w <= capacity - weight]
        points.extend(shifted)
        points.sort()
        retained = []
        best = -1
        for w, v in best_at_each_weight(points):
            if v > best:
                retained.append((w, v))
                best = v
        points = retained
    return points


def best_at_each_weight(points):
    # Equal-weight points arrive consecutively, with their best value last.
    for index, point in enumerate(points):
        if index + 1 == len(points) or points[index + 1][0] != point[0]:
            yield point


def meet_in_middle(items, capacity):
    middle = len(items) // 2
    left = frontier(items[:middle], capacity)
    right = frontier(items[middle:], capacity)
    right_index = len(right) - 1
    best = 0
    for weight, value in left:
        while weight + right[right_index][0] > capacity:
            right_index -= 1
        best = max(best, value + right[right_index][1])
    return best


def solve(items, capacity):
    total_weight = sum(w for w, _ in items)
    total_value = sum(v for _, v in items)
    if total_weight <= capacity:
        return total_value

    weight_unit = gcd(*(w for w, _ in items))
    if weight_unit > 1:
        capacity //= weight_unit
        items = [(w // weight_unit, v) for w, v in items]

    # At most capacity // weight items of any single weight can be used.
    # Keep the most valuable ones when there are many items per weight.
    if len(items) > 4 * capacity:
        groups = [[] for _ in range(capacity + 1)]
        for weight, value in items:
            groups[weight].append(value)
        items = [(weight, value)
                 for weight, values in enumerate(groups[1:], 1)
                 for value in nlargest(capacity // weight, values)]
        total_value = sum(v for _, v in items)

    if len(items) <= 12 and capacity > 512:
        return meet_in_middle(items, capacity)
    width = total_value.bit_length() + 1
    if capacity * width <= min(1_000_000, total_value * 85):
        return capacity_dp(items, capacity, total_value)
    if total_value * len(items) <= 2_000_000:
        return value_dp(items, capacity, total_value)
    if capacity * len(items) <= 2_000_000:
        return capacity_dp(items, capacity, total_value)
    return meet_in_middle(items, capacity)


def solve_batch(data):
    numbers = map(int, data.split())
    answers = []
    for _ in range(next(numbers)):
        count = next(numbers)
        capacity = next(numbers)
        pairs = zip(numbers, numbers)
        items = [(weight, value) for weight, value in islice(pairs, count)
                 if weight <= capacity and value]
        answers.append(str(solve(items, capacity)))
    return ('\n'.join(answers) + '\n').encode()


if __name__ == '__main__':
    name, = listdir('/input')
    with open('/input/' + name, 'rb') as source:
        answer = solve_batch(source.read())
    with open('/output/' + name[:-3] + '.out', 'wb') as output:
        output.write(answer)
