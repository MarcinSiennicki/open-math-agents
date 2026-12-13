from fractions import Fraction
import bisect
import hashlib
import itertools
import json
import math
import sys
from time import perf_counter

import numpy as np
from functools import lru_cache


def subsystem(columns, steps):
    """Perron seed of the shears wholly within one block, in each charge."""
    index = {x:i for i,x in enumerate(columns)}
    all_words = np.arange(1 << (3*len(index)),dtype=np.int32)
    pop = np.bitwise_count(all_words)
    gates = []
    depth, long = steps[-1]
    for x in reversed(range(depth)):
        for advance,t in steps[:-1]:
            y = (x+advance)%depth
            if x not in index or y not in index:
                continue
            jump = t-(long if x+advance>=depth else 0)
            for l in reversed(range(3)):
                a = 1 << (3*index[x]+l)
                b = 1 << (3*index[y]+(l+jump)%3)
                selected = (all_words & (a|b)) == (a if x%2 else b)
                dest = all_words[selected]
                gates.append((dest,dest^(a|b)))
    q = np.ones(len(all_words),dtype=np.float64)
    for step in range(28):
        for dst,src in gates:
            if step%2 == 0:
                dst,src = src,dst
            q[dst] += q[src]
        scale = np.zeros(len(columns)*3+1,dtype=np.float64)
        np.maximum.at(scale,pop,q)
        q /= scale[pop]
    return np.log(q)


class Seed:
    """Regenerate the positive, lane-invariant motif initializer in small tiles."""

    def __init__(self, path, anchor):
        depth = anchor.c
        self.width = 3*depth
        self.split = 3*(depth//2)
        order = tuple((2*i)%depth for i in range(depth))
        groups = order[:depth//2], order[depth//2:]
        a = subsystem(groups[0], STEPS)
        b = subsystem(groups[1], STEPS)
        left_pop = np.bitwise_count(np.arange(len(a), dtype=np.uint32))
        self.left = np.exp(np.array(CHARGE_OFFSETS)[left_pop]+a).astype(np.float32)
        self.right = np.exp(b).astype(np.float32)
        code = np.arange(4096, dtype=np.uint32)
        lane = sum(1 << (3*i) for i in range(4))
        rotated = ((code & lane) << 2) | ((code & (6*lane)) >> 1)
        twice = ((rotated & lane) << 2) | ((rotated & (6*lane)) >> 1)
        canonical = np.minimum(np.minimum(code, rotated), twice)
        patterns, inverse = np.unique(canonical, return_inverse=True)
        table = np.stack([np.fromstring(row, dtype=np.float32, sep=" ")
                          for row in MOTIF_COEFFICIENTS])
        if table.shape != (depth, len(patterns)) or not np.isfinite(table).all():
            raise ArithmeticError("invalid motif coefficient table")
        self.motifs = table[:, inverse]
        axis = {x:i for i,x in enumerate(anchor.order)}
        self.priority = [axis[(2*j)%depth] for j in range(depth)]
        self.ranges = []
        for p,base,w,view in anchor.blocks:
            tail = anchor.tails[p]
            for h,interval,shape in tail.dense_blocks(w):
                self.ranges.append((view.start+interval.start,view.start+interval.stop,
                                    base,3*(p+1),tail,h,w-h,shape[1]))
        self.starts = [interval[0] for interval in self.ranges]

    def __call__(self, masks):
        arranged = np.zeros(len(masks),dtype=np.uint64)
        for i,k in enumerate(self.priority):
            arranged |= ((masks >> (3*k)) & 7) << (3*i)
        q = self.left[arranged & ((1 << self.split)-1)] * self.right[arranged >> self.split]
        delta = np.zeros(len(masks),dtype=np.float32)
        for lut in self.motifs:
            delta += lut[arranged & 4095]
            arranged = (arranged >> 3) | ((arranged & 7) << (self.width-3))
        q *= np.exp(delta)
        return q

    def fill(self, anchor, v):
        for p,base,w,view in anchor.blocks:
            for idx,tail in anchor.tails[p].chunks(w,1 << 16):
                v[idx+view.start] = self((tail << (3*(p+1))) | base)

    def rows(self, region):
        cursor = region.start
        stop = region.stop
        q = np.empty(stop-cursor,dtype=np.float32)
        k = bisect.bisect_right(self.starts,cursor)-1
        while cursor<stop:
            first,last,base,shift,tail,h,l,cols = self.ranges[k]
            end = min(last,stop)
            row,col = np.divmod(np.arange(cursor-first,end-first),cols)
            part = ((tail.high.words[h][row].astype(np.uint64) << tail.low.bits)
                    | tail.low.words[l][col])
            q[cursor-region.start:end-region.start] = self((part << shift) | base)
            cursor = end
            k += 1
        return q


class WordAxis:
    def __init__(self, bits):
        self.bits = bits
        all_words = np.arange(1 << bits, dtype=np.uint32)
        self.pop = np.bitwise_count(all_words)
        self.words = [all_words[self.pop == w] for w in range(bits + 1)]
        self.ranks = np.empty(len(all_words), dtype=np.int32)
        for words in self.words:
            self.ranks[words] = np.arange(len(words), dtype=np.int32)

    @lru_cache(maxsize=384)
    def pairs(self, weight, select, pattern):
        values = self.words[weight]
        dest = np.flatnonzero((values & select) == pattern)
        src = self.ranks[values[dest] ^ select]
        return dest, src


class Tail:
    """Fixed-weight words grouped into rectangular blocks by axis weight."""

    def __init__(self, bits):
        low_bits = bits // 2
        self.low = WordAxis(low_bits)
        self.high = WordAxis(bits - low_bits)
        self.bits = bits
        self.mask = (1 << low_bits) - 1
        self.starts = np.zeros((bits+1, self.high.bits+2), dtype=np.int64)
        self.sizes = np.array([len(w) for w in self.low.words], dtype=np.int64)
        for total, starts in enumerate(self.starts):
            for h, row in enumerate(self.high.words):
                l = total-h
                starts[h+1] = starts[h] + (len(row) * self.sizes[l] if 0 <= l <= low_bits else 0)
            assert starts[-1] == math.comb(bits, total)

    def rank(self, word, weight):
        if np.ndim(weight):
            low, high = word & self.mask, word >> self.low.bits
            h = self.high.pop[high].astype(np.int32)
            return self.starts[weight,h] + self.sizes[weight-h]*self.high.ranks[high] + self.low.ranks[low]
        return self.high_map(weight)[word >> self.low.bits] + self.low.ranks[word & self.mask]

    def high_map(self, weight):
        if not hasattr(self, "high_offsets"):
            self.high_offsets = {}
        if weight not in self.high_offsets:
            h = self.high.pop
            l = np.clip(weight-h.astype(np.int16), 0, self.low.bits)
            self.high_offsets[weight] = (
                self.starts[weight,h] + self.sizes[l]*self.high.ranks
            ).astype(np.int32)
        return self.high_offsets[weight]

    def dense_blocks(self, weight):
        starts = self.starts[weight]
        for h, rows in enumerate(self.high.words):
            if starts[h] != starts[h+1]:
                shape = len(rows), int(self.sizes[weight-h])
                yield h, slice(starts[h], starts[h+1]), shape

    def chunks(self, weight, chunk):
        for h, region, shape in self.dense_blocks(weight):
            low = self.low.words[weight-h]
            high = self.high.words[h]
            ncols = shape[1]
            rows_per_tile = max(1, chunk//ncols)
            for i in range(0, len(high), rows_per_tile):
                stop = min(i+rows_per_tile, len(high))
                ids = np.arange(region.start+i*ncols, region.start+stop*ncols, dtype=np.int64)
                words = ((high[i:stop].astype(np.uint64)[:,None] << self.low.bits)
                         | low[None,:]).ravel()
                yield ids, words

    def gate(self, values, weight, select, pattern, batch):
        low_mask, high_mask = select & self.mask, select >> self.low.bits
        low_pattern, high_pattern = pattern & self.mask, pattern >> self.low.bits
        delta_h = high_mask.bit_count() - 2*high_pattern.bit_count()
        dense = {h: values[r].reshape(shape) for h, r, shape in self.dense_blocks(weight)}
        for h, dst in dense.items():
            if h+delta_h not in dense:
                continue
            src = dense[h+delta_h]
            rows, old_rows = self.high.pairs(h, high_mask, high_pattern)
            cols, old_cols = self.low.pairs(weight-h, low_mask, low_pattern)
            if not len(rows) or not len(cols):
                continue
            step = max(1, batch//len(cols))
            for i in range(0, len(rows), step):
                d, s = rows[i:i+step], old_rows[i:i+step]
                if not high_mask:
                    dst[d[0]:d[-1]+1, cols] += src[s[0]:s[-1]+1, old_cols]
                elif not low_mask:
                    dst[d, :] += src[s, :]
                else:
                    dst[d[:,None], cols] += src[s[:,None], old_cols]


class AnchorSweep:
    def __init__(self, steps, order=None):
        c, long_lane = steps[-1]
        self.c = c
        self.weight = 3*c//2
        assert self.weight % 3 and c <= 11
        self.order = tuple(range(c)) if order is None else order
        priority = {x:i for i,x in enumerate(self.order)}
        self.heads = sum(1 << (3*x) for x in range(c))
        self.tails = [Tail(3*(c-p-1)) for p in range(c)]
        self.spread = np.zeros(1 << c, dtype=np.uint64)
        for prefix in range(1, 1 << c):
            bit = prefix & -prefix
            self.spread[prefix] = int(self.spread[prefix ^ bit]) | (1 << (3*(bit.bit_length()-1)))
        # Two lookup halves extract all lane-0 bits, without a loop per word.
        positions = np.arange(1 << 15, dtype=np.uint32)
        self.extract = np.zeros(len(positions), dtype=np.int32)
        for b in range(5):
            self.extract |= ((positions >> (3*b)) & 1).astype(np.int32) << b
        ids = 2*((1 << c)-1)
        self.offset = np.zeros(ids+1, dtype=np.int64)
        self.blocks = []
        for p, tail in enumerate(self.tails):
            for prefix in range(1 << p):
                for minority in (0, 1):
                    # Code 1 represents a one in lane 0; code 6 a zero in lane 0.
                    anchor = 6 if minority else 1
                    base = 7*int(self.spread[prefix]) + (anchor << (3*p))
                    w = self.weight - base.bit_count()
                    j = 2*((1 << p)-1+prefix) + minority
                    count = math.comb(tail.bits,w) if 0 <= w <= tail.bits else 0
                    self.offset[j+1] = self.offset[j]+count
                    if count:
                        self.blocks.append((p, base, w, slice(self.offset[j], self.offset[j+1])))
        self.count = int(self.offset[-1])
        assert self.count*3 == math.comb(3*c,self.weight)
        self.schedule = []
        for x in reversed(range(c)):
            for d, t in steps[:-1]:
                y = (x+d)%c
                first, second = priority[x], priority[y]
                jump = t-(long_lane if x+d >= c else 0)
                gates = tuple((1 << (3*first+l), 1 << (3*second+(l+jump)%3)) for l in range(3))
                self.schedule.append((min(first,second), x%2, gates, max(first,second)))

    def rotate(self, word):
        return ((word & self.heads) << 2) | ((word & (self.heads*6)) >> 1)

    def rank(self, word):
        nonuniform = ((word ^ (word >> 1)) | (word ^ (word >> 2))) & self.heads
        first = nonuniform & -nonuniform
        p = np.bitwise_count(first-1).astype(np.int32)//3
        tags = (word >> (3*p).astype(np.uint64)) & 7
        lane1 = (tags == 2) | (tags == 5)
        lane2 = (tags == 4) | (tags == 3)
        rotated = self.rotate(word)
        canonical = np.where(lane1, rotated, np.where(lane2, self.rotate(rotated), word))
        u = self.extract[canonical & 32767] | (self.extract[(canonical >> 15) & 32767] << 5)
        if self.c == 11:
            u |= ((canonical >> 30) & 1).astype(np.int32) << 10
        prefix = u & ((1 << p)-1)
        kind = (np.bitwise_count(tags) == 2)
        result = np.empty(word.shape, dtype=np.int64)
        for depth in np.unique(p):
            rows = p == depth
            mask = canonical[rows]
            base = mask & np.uint64((1 << (3*(int(depth)+1)))-1)
            index = 2*((1 << int(depth))-1+prefix[rows]) + kind[rows]
            weight = self.weight - np.bitwise_count(base).astype(np.int32)
            result[rows] = self.offset[index] + self.tails[depth].rank(mask >> (3*(int(depth)+1)),weight)
        return result

    def apply_group(self, values, group, flip, chunk=1 << 16, components=False):
        stable, parity, gates, other = group
        s = parity ^ flip
        for p, _, w, view in self.blocks:
            if p >= stable:
                break
            shift = 3*(p+1)
            for a,b in gates:
                self.tails[p].gate(values[view], w, (a|b) >> shift, (a if s else b) >> shift, chunk)

        if components:
            self.component_gates(values, stable, other, gates, s, chunk)
            return

        # If an anchor moves, count eligible destinations before applying the
        # simultaneous gate. Each flipped bit pair removes one eligibility;
        # work in descending order so all source values are still old.
        sub = [0]*8
        for j in range(1,8):
            b = j & -j
            a0,b0 = gates[b.bit_length()-1]
            sub[j] = sub[j ^ b] | a0 | b0
        for active in (3,2,1):
            for p, base, w, view in self.blocks:
                if p < stable:
                    continue
                for local, word in self.tails[p].chunks(w,chunk):
                    word = (word << (3*(p+1))) | base
                    eligible = np.zeros(len(word), dtype=np.uint8)
                    for j,(a,b) in enumerate(gates):
                        eligible |= ((word & (a|b)) == (a if s else b)).astype(np.uint8) << j
                    match = np.bitwise_count(eligible) == active
                    if not match.any():
                        continue
                    rows = local[match]+view.start
                    word, eligible = word[match], eligible[match]
                    for j in range(1,8):
                        if j.bit_count() > active:
                            continue
                        valid = (eligible & j) == j
                        if valid.any():
                            values[rows[valid]] += values[self.rank(word[valid] ^ sub[j])]

    def component_layout(self, exterior, pattern):
        """The omitted suffix cannot change the first nonuniform column."""
        word = exterior | pattern
        nonuniform = ((word ^ (word >> 1)) | (word ^ (word >> 2))) & self.heads
        p = ((nonuniform & -nonuniform).bit_length()-1)//3
        tag = (word >> (3*p)) & 7
        turn = (0,0,1,2,2,1,0)[tag]
        for _ in range(turn):
            word = int(self.rotate(word))
            pattern = int(self.rotate(pattern))
        base = word & ((1 << (3*(p+1)))-1)
        prefix = sum(((base >> (3*i))&1) << i for i in range(p))
        index = 2*((1 << p)-1+prefix) + (tag.bit_count()==2)
        return p, turn, pattern, self.weight-base.bit_count(), int(self.offset[index])

    def component_rank_plan(self, layouts):
        # A local pattern changes at most six bits. Many patterns reuse the
        # same rank on one side of the rectangular tail. Compute that rank
        # once per suffix tile and add the two rank contributions per row.
        split = {}
        low = {}
        high = {}
        groups = []
        for layout in layouts:
            group = []
            for depth, turn, mask, weight, offset in layout:
                tail = self.tails[depth]
                source = split.setdefault((depth, turn), len(split))
                word = mask >> (3*(depth+1))
                lo = low.setdefault((source, word & tail.mask), len(low))
                hi = high.setdefault((source, word >> tail.low.bits, weight), len(high))
                group.append((lo, hi, offset))
            groups.append(group)
        parts = [(turn, 3*(depth+1), self.tails[depth]) for depth, turn in split]
        low = [(source, local, parts[source][2].low.ranks) for source, local in low]
        high = [(source, local, parts[source][2].high_map(weight)) for source, local, weight in high]
        return parts, low, high, groups

    def component_update(self, values, ids):
        block = values[ids]
        for bit in (1, 2, 4):
            if bit >= ids.shape[0]:
                break
            stripes = block.reshape(-1, 2*bit, ids.shape[1])
            stripes[:, :bit, :] += stripes[:, bit:, :]
        # The all-source pattern has no destination on any shear.
        values[ids[:-1]] = block[:-1]

    def component_gates(self, values, first, second, gates, s, chunk):
        # Freeze the 3(c-2) exterior bits. Their first nonuniform column
        # orients the orbit independently of which short edges are used.
        # A local pair has type 00, 11 or mixed. Each group of mixed pairs
        # gives an independent dense update on at most eight local states.
        out_depth = self.c-2
        left = (1 << (3*first))-1
        middle = ((1 << (3*(second-1)))-1) ^ left

        def place(word):
            return ((word & left) | ((word & middle) << 3)
                    | ((word & ~np.uint64(left | middle)) << 6))

        by_weight = {}
        for choices in itertools.product(range(3),repeat=3):
            if 1 not in choices:
                continue
            initial = 0
            toggles = []
            for kind,(a,b) in zip(choices,gates):
                if kind == 2:
                    initial |= a|b
                elif kind == 1:
                    initial |= a if s else b
                    toggles.append(a|b)
            patterns = [initial]
            for toggle in reversed(toggles):
                patterns += [p ^ toggle for p in patterns]
            by_weight.setdefault(self.weight-sum(choices),[]).append(np.array(patterns,dtype=np.uint64))

        for w, patterns in by_weight.items():
            for p in range(first,out_depth):
                tail = self.tails[p+2]
                for prefix in range(1 << p):
                    for anchor in (1,6):
                        exterior = 7*int(self.spread[prefix]) + (anchor << (3*p))
                        weight = w-exterior.bit_count()
                        if not 0 <= weight <= tail.bits:
                            continue
                        fixed = int(place(np.uint64(exterior)))
                        layouts = [[self.component_layout(fixed,int(mask)) for mask in local] for local in patterns]
                        shared = math.comb(tail.bits, weight) >= 1024
                        if shared:
                            parts, low, high, plans = self.component_rank_plan(layouts)
                        for _, suffix in tail.chunks(weight,max(1,chunk//8)):
                            frozen = place((suffix << (3*(p+1))) | exterior)
                            rotated = self.rotate(frozen)
                            views = (frozen,rotated,self.rotate(rotated))
                            if shared:
                                lhs = [(views[turn] >> shift) & tail.mask for turn, shift, tail in parts]
                                rhs = [views[turn] >> (shift+tail.low.bits) for turn, shift, tail in parts]
                                left_ranks = [ranks[lhs[source] | local] for source, local, ranks in low]
                                right_ranks = [ranks[rhs[source] | local] for source, local, ranks in high]
                                for plan in plans:
                                    ids = np.empty((len(plan), len(frozen)), dtype=np.int32)
                                    for j, (lo, hi, offset) in enumerate(plan):
                                        ids[j] = offset + left_ranks[lo] + right_ranks[hi]
                                    self.component_update(values, ids)
                            else:
                                for layout in layouts:
                                    ids = np.empty((len(layout), len(frozen)), dtype=np.int32)
                                    for j, (depth, turn, mask, weight0, offset) in enumerate(layout):
                                        words = (views[turn] | mask) >> (3*(depth+1))
                                        ids[j] = offset + self.tails[depth].rank(words, weight0)
                                    self.component_update(values, ids)

        # Rotation can act within the local pairs when the exterior is entirely
        # uniform. This exceptional set is small and closed. Evaluate its
        # branch sum from a frozen snapshot indexed by genuine full orbits.
        local_mask = sum(a|b for a,b in gates)
        pos = [i for i in range(3*self.c) if local_mask & (1 << i)]
        local = [sum(1 << b for j,b in enumerate(pos) if pattern >> j & 1) for pattern in range(64)]
        exteriors = 7*self.spread[:1 << out_depth]
        payload = place(exteriors)
        words = np.array([int(frozen)|inside for frozen in payload for inside in local
                          if int(frozen).bit_count()+inside.bit_count() == self.weight],dtype=np.uint64)
        if not len(words):
            return
        ids, indices = np.unique(self.rank(words),return_index=True)
        words = words[indices]
        before = values[ids]
        branch = np.zeros((len(ids),8),dtype=values.dtype)
        branch[:,0] = before
        for count in range(1,8):
            eligible = np.ones(len(words),dtype=bool)
            toggle = 0
            for l,(a,b) in enumerate(gates):
                if count >> l & 1:
                    eligible &= (words & (a|b)) == (a if s else b)
                    toggle |= a|b
            target = self.rank(words[eligible] ^ toggle)
            lookup = np.searchsorted(ids,target)
            assert np.array_equal(ids[lookup],target)
            branch[eligible,count] = before[lookup]
        for width in (1,2,4):
            pair = branch.reshape(len(ids),-1,2*width)
            pair[:,:,0] += pair[:,:,width]
        values[ids] = branch[:,0]

    def apply(self, values, flip, chunk=1 << 16, components=False):
        for group in self.schedule:
            self.apply_group(values,group,flip,chunk,components)


class FastSeed(Seed):
    def __init__(self, path, anchor):
        super().__init__(path, anchor)
        self.cut = self.width//2
        self.mask = (1 << self.cut)-1
        self.permute = [np.zeros(1 << width, dtype=np.uint64)
                        for width in (self.cut, self.width-self.cut)]
        for half, table in enumerate(self.permute):
            start = half*self.cut
            width = (len(table)-1).bit_length()
            keys = np.arange(len(table), dtype=np.uint64)
            for dest, source in enumerate(self.priority):
                for lane in range(3):
                    bit = 3*source+lane-start
                    if 0 <= bit < width:
                        table |= ((keys >> bit)&1) << (3*dest+lane)
        split_col = self.split//3
        depth = self.width//3
        self.local = [np.zeros(len(part), dtype=np.float32) for part in (self.left, self.right)]
        self.crossing = []
        for j, lookup in enumerate(self.motifs):
            if j+4 <= split_col:
                half, local_col = 0, j
            elif split_col <= j and j+4 <= depth:
                half, local_col = 1, j-split_col
            else:
                self.crossing.append((j, lookup))
                continue
            words = np.arange(len(self.local[half]), dtype=np.uint32)
            self.local[half] += lookup[(words >> (3*local_col))&4095]

    def __call__(self, masks):
        arranged = self.permute[0][masks & self.mask] | self.permute[1][masks >> self.cut]
        left, right = arranged & ((1 << self.split)-1), arranged >> self.split
        q = self.left[left] * self.right[right]
        delta = self.local[0][left] + self.local[1][right]
        depth = self.width//3
        for j, lookup in self.crossing:
            window = arranged >> (3*j)
            if j+4 > depth:
                window |= arranged << (3*(depth-j))
            delta += lookup[window & 4095]
        q *= np.exp(delta)
        return q


class TiledSeed(FastSeed):
    def rearrange(self, words):
        return self.permute[0][words & self.mask] | self.permute[1][words >> self.cut]

    @lru_cache(maxsize=32)
    def axes(self, base, shift, tail, h, low_weight):
        low = self.rearrange((tail.low.words[low_weight].astype(np.uint64) << shift) | base)
        high = self.rearrange(tail.high.words[h].astype(np.uint64) << (shift+tail.low.bits))
        depth = self.width//3

        def keys(axis):
            windows = []
            for j, _ in self.crossing:
                window = axis >> (3*j)
                if j+4 > depth:
                    window |= axis << (3*(depth-j))
                windows.append((window & 4095).astype(np.intp))
            return ((axis & ((1 << self.split)-1)).astype(np.intp),
                    (axis >> self.split).astype(np.intp), *windows)

        return keys(low), keys(high)

    def evaluate(self, lo, hi):
        left, right = lo[0] | hi[0], lo[1] | hi[1]
        q = self.left[left] * self.right[right]
        delta = self.local[0][left] + self.local[1][right]
        for l, h, (_, lookup) in zip(lo[2:], hi[2:], self.crossing):
            delta += lookup[l | h]
        q *= np.exp(delta)
        return q

    def rows(self, region):
        cursor = region.start
        stop = region.stop
        q = np.empty(stop-cursor, dtype=np.float32)
        k = bisect.bisect_right(self.starts, cursor)-1
        while cursor < stop:
            first, last, base, shift, tail, h, low_weight, cols = self.ranges[k]
            end = min(last, stop)
            if shift > 6:
                row, col = np.divmod(np.arange(cursor-first, end-first), cols)
                parts = ((tail.high.words[h][row].astype(np.uint64) << tail.low.bits)
                         | tail.low.words[low_weight][col])
                q[cursor-region.start:end-region.start] = self((parts << shift) | base)
            else:
                lo, hi = self.axes(base, shift, tail, h, low_weight)
                while cursor < end:
                    row, col = divmod(cursor-first, cols)
                    if col == 0 and end-cursor >= cols:
                        nrows = (end-cursor)//cols
                        low = tuple(x[None, :] for x in lo)
                        high = tuple(x[row:row+nrows, None] for x in hi)
                        count = nrows*cols
                    else:
                        count = min(cols-col, end-cursor)
                        low = tuple(x[col:col+count] for x in lo)
                        high = tuple(x[row] for x in hi)
                    output = cursor-region.start
                    q[output:output+count] = self.evaluate(low, high).ravel()
                    cursor += count
            cursor = end
            k += 1
        return q

    def fill(self, anchor, v):
        for start in range(0, len(v), 1 << 16):
            tile = slice(start, min(start+(1 << 16), len(v)))
            v[tile] = self.rows(tile)


def pack_codes(codes, width):
    if width < 8:
        shifts = np.arange(width, dtype=np.uint16)
        return np.packbits(((codes[..., None] >> shifts) & 1).astype(np.uint8),
                           axis=None, bitorder="little")
    groups = codes.reshape(-1, 8)
    packed = np.empty((len(groups), width), dtype=np.uint8)
    for j in range(width):
        symbol, shift = divmod(8*j, width)
        byte = groups[:, symbol] >> shift
        if shift+8 > width:
            byte |= groups[:, symbol+1] << (width-shift)
        packed[:, j] = byte
    return packed.reshape(-1)


def unpack_codes(payload, width, block):
    if width < 8:
        bits = np.unpackbits(payload, bitorder="little").reshape(-1, block, width)
        powers = 1 << np.arange(width, dtype=np.uint16)
        return (bits*powers).sum(axis=2, dtype=np.uint16)
    groups = payload.reshape(-1, width)
    codes = np.empty((len(groups), 8), dtype=np.uint16)
    for j in range(8):
        byte, shift = divmod(j*width, 8)
        word = groups[:, byte].astype(np.uint32)
        if shift+width > 8:
            word |= groups[:, byte+1].astype(np.uint32) << 8
        if shift+width > 16:
            word |= groups[:, byte+2].astype(np.uint32) << 16
        codes[:, j] = (word >> shift)&((1 << width)-1)
    return codes.reshape(-1, block)


class AdaptiveStorage:
    block = 128
    stride = 170
    blocks_per_tile = 256

    def __init__(self, values, predictor, global_budget=False, target_step=None):
        self.size = len(values)
        self.predictor = predictor
        blocks = (self.size + self.block - 1) // self.block
        self.base = np.empty(blocks, dtype=np.float32)
        self.step = np.empty(blocks, dtype=np.float32)
        self.width = np.empty(blocks, dtype=np.uint8)
        self.offset = None
        if target_step is not None:
            if target_step <= 0 or global_budget:
                raise ValueError("use one positive calibrated step or a global fit")
            tiles = (blocks+self.blocks_per_tile-1)//self.blocks_per_tile
            self.offset = np.empty(tiles+1, dtype=np.int32)
            self.offset[0] = 0
        elif global_budget:
            spans = np.empty(blocks, dtype=np.float32)
            for i, j, region in self.tiles():
                logs = np.log2(self.padded(values[region], j-i)) - self.prediction(i, j, region)
                spans[i:j] = logs.max(axis=1)-logs.min(axis=1)
            self.width[:] = self.allocate(spans)
            del spans
            widths_by_tile = np.add.reduceat(self.width, np.arange(0, blocks, self.blocks_per_tile),
                                              dtype=np.int32)
            self.offset = np.empty(len(widths_by_tile)+1, dtype=np.int32)
            self.offset[0] = 0
            np.cumsum(widths_by_tile, dtype=np.int32, out=self.offset[1:])
            self.offset *= self.block//8
        capacity = blocks*self.stride if target_step is not None else self.byte_start(blocks)
        self.data = np.empty(capacity, dtype=np.uint8)
        self.hash = hashlib.sha256()
        max_step = 0.0
        for i, j, region in self.tiles():
            word = values[region]
            padded = self.padded(word, j-i)
            prediction = self.prediction(i, j, region)
            residual = np.log2(padded) - prediction
            base = residual.min(axis=1)
            span = residual.max(axis=1) - base
            if target_step is not None:
                bits = np.clip(np.ceil(np.log2(1 + span/target_step)), 1, 16).astype(np.uint8)
                end = self.byte_start(i) + int(bits.sum())*(self.block//8)
                if end > capacity:
                    raise ArithmeticError("calibrated step exceeded packing budget")
                self.offset[(j+self.blocks_per_tile-1)//self.blocks_per_tile] = end
            else:
                bits = self.width[i:j] if global_budget else self.allocate(span)
            levels = (1 << bits.astype(np.int32)) - 1
            step = span / levels
            divisor = np.where(span > 0, step, 1)
            code = np.clip(np.rint((residual - base[:, None]) / divisor[:, None]),
                           0, levels[:, None]).astype(np.uint16)
            self.base[i:j] = base
            self.step[i:j] = step
            self.width[i:j] = bits
            pos = self.byte_start(i)
            for width in np.unique(bits):
                group = code[bits == width]
                pack = pack_codes(group, int(width))
                self.data[pos:pos+len(pack)] = pack
                pos += len(pack)
            if pos > self.byte_start(j):
                raise ArithmeticError("packed tile overflow")
            restored = self.decode(i, j, prediction)[:len(word)]
            max_step = max(max_step, float(step.max()))
            word[:] = restored
            self.hash.update(memoryview(word).cast("B"))
        print(f"Maximum block step {max_step:.9f} in log2 units", flush=True)

    def byte_start(self, index):
        if self.offset is None:
            return index*self.stride
        tile = (index+self.blocks_per_tile-1)//self.blocks_per_tile
        return int(self.offset[tile])

    def allocate(self, span):
        ceil = float(span.max())
        if ceil == 0:
            return np.ones(len(span), dtype=np.uint8)
        lo, hi = ceil / 65535, ceil
        budget = len(span) * self.stride * 8 // self.block
        for _ in range(14):
            mid = (lo + hi) / 2
            count = np.clip(np.ceil(np.log2(1 + span / mid)), 1, 16)
            if count.sum() <= budget:
                hi = mid
            else:
                lo = mid
        return np.clip(np.ceil(np.log2(1 + span / hi)), 1, 16).astype(np.uint8)

    def tiles(self):
        for i in range(0, len(self.base), self.blocks_per_tile):
            j = min(i+self.blocks_per_tile, len(self.base))
            yield i, j, slice(i*self.block, min(j*self.block, self.size))

    def padded(self, values, blocks):
        padded = np.empty(blocks*self.block, dtype=np.float32)
        padded[:len(values)] = values
        padded[len(values):] = values[-1]
        return padded.reshape(blocks, self.block)

    def prediction(self, i, j, region):
        if self.predictor is None:
            return np.float32(0)
        return self.padded(np.log2(self.predictor.rows(region)), j-i)

    def decode(self, i, j, prediction):
        code = np.empty((j-i, self.block), dtype=np.uint16)
        pos = self.byte_start(i)
        bits = self.width[i:j]
        for width in np.unique(bits):
            select = bits == width
            size = int(select.sum()) * self.block * int(width) // 8
            code[select] = unpack_codes(self.data[pos:pos+size], int(width), self.block)
            pos += size
        return np.exp2(prediction + self.base[i:j,None] + code.astype(np.float32)*self.step[i:j,None]).reshape(-1)

    def max_ratio(self, values, tile_ratio):
        largest = 0
        digest = hashlib.sha256()
        for i, j, region in self.tiles():
            witness = self.decode(i, j, self.prediction(i,j,region))[:region.stop-region.start]
            digest.update(memoryview(witness).cast("B"))
            largest = max(largest, tile_ratio(witness, values[region]))
        if digest.digest() != self.hash.digest():
            raise ArithmeticError("witness did not decode identically")
        return largest


def sweep(op, v, flip):
    for group in op.schedule:
        op.apply_group(v,group,flip,components=group[0]<=1)


def tile_ratio(witness,values):
    x = witness.view(np.uint32)
    y = values.view(np.uint32)
    if min(x.min(),y.min()) < 1<<23 or max(x.max(),y.max()) >= 255<<23:
        raise ArithmeticError("non-normal value in proof ratio")
    shift = (y >> 23).astype(np.int32) - (x >> 23).astype(np.int32) - 20
    if shift.min() < 0 or shift.max() > 39:
        raise ArithmeticError("ratio shift outside exact range")
    numer = ((y & 0x7FFFFF) | 0x800000).astype(np.uint64) << shift.astype(np.uint64)
    denom = ((x & 0x7FFFFF) | 0x800000).astype(np.uint64)
    return int(((numer+denom-1)//denom).max())


def two_sweeps(op, v):
    sweep(op, v, True)
    sweep(op, v, False)


def add_seed(values, model, coefficient):
    for start in range(0, len(values), 1 << 16):
        tile = slice(start, min(start+(1 << 16), len(values)))
        values[tile] += coefficient*model.rows(tile)


def scaled_period(op, values, shift):
    two_sweeps(op, values)
    np.ldexp(values, -shift, out=values)


def exp_lower(x):
    term = total = Fraction(1)
    for k in range(1, 211):
        term = term * x / k
        total += term
    return total


# One fitted four-column table per starting column.
# Each table uses ascending orbit representatives of the three lane rotations.
MOTIF_COEFFICIENTS = (
    """
1.37499142 0.322905958 -0.487952292 -1.35403204 1.04570615 0.130396262 0.0930057541 -0.873341262 0.934350669
-0.1767506 -0.000812251761 -0.905010045 0.727161586 0.745620966 -0.352284253 -0.533226609 0.370497704
0.367222071 -0.488602579 -0.540349305 0.231938198 0.0725590885 -0.119068094 -0.267833799 1.36905193
-0.012499324 0.470584333 -0.701654255 0.580367267 -0.634274244 -0.374041289 -1.29906392 0.531909585
-0.768051445 -0.336862594 -1.41786683 1.69271863 0.265569687 0.555670798 -0.459373951 1.02439702 0.562437654
0.116646208 -0.317366689 0.211846814 0.136982426 -0.654458582 -0.761784494 0.0635490716 -0.181146577
-0.868992031 -1.02552795 0.991382599 0.989290357 -0.026567122 0.00753893796 1.22975087 -0.160018563 1.16250193
-0.0474778935 0.087281473 -1.0119226 -0.16077131 -0.956659794 0.412418872 -0.873238623 0.142293826
-0.865607977 1.05589986 -0.168803081 0.624673784 -0.339699775 0.777966261 0.258990228 0.736287653 0.238023803
-0.310177505 -0.466621548 -0.455721617 -0.59373194 -0.253014803 -0.491365641 -0.398559272 -0.6079005
0.388940394 0.330632567 0.01720999 -0.0335346945 0.950474858 0.0368628688 -0.0965019017 -0.712945402
0.877215326 -0.332537144 -0.274433345 -1.1007812 0.506645381 -0.759704649 -0.700328231 -1.66996098 2.04326582
0.496540129 0.840763569 -0.510658145 0.142715514 1.06141686 -0.61974448 0.212915733 -0.0684208348 0.63187325
-0.950650632 -0.300728023 -0.248563677 0.118332572 -1.25971854 -0.825909197 1.06097841 1.14453757
-0.0565750971 0.158768579 0.838482499 0.0209834334 0.462165833 -0.00591331581 0.433612257 -0.64517355
-0.0764641836 -0.767731071 0.182825893 -0.964145064 -0.220611021 -1.14814889 1.59595168 -0.0218125694
0.826576293 -0.349338442 0.014770058 0.779095411 -0.0264256876 0.884900272 -0.617700636 -0.0517977327
-0.882225513 -0.126856506 -0.598442137 -0.285932422 -0.910799921 -0.272941858 0.467641532 0.489469111
-0.0523440503 0.285815209 0.587171674 0.367138922 -0.139447704 -0.977623761 0.205600739 -0.461940199
-0.28148675 -1.18869197 1.48313296 0.488327593 0.886237085 -0.327922374 -0.337545723 0.708888412 -1.22335672
-0.469254076 0.730972528 1.42125332 -0.264986575 0.160664842 -0.927633822 -0.26414758 0.203527257 0.588493645
1.26070952 0.343082339 0.763646305 -0.416948169 0.262829632 -0.811404347 -0.459808737 -1.46140671 1.20969474
0.0126464022 0.477330804 -0.771933496 0.78650701 -0.388646543 0.152036577 -0.922724545 1.60972369 0.975108325
0.357006133 -0.148595139 0.105463795 -0.190498054 -0.908978343 -1.03326452 0.887814879 0.602944732
-0.178517848 -0.434979618 0.298814207 0.0796210989 -0.353163332 -0.602119684 1.43605769 0.0281646885
1.18294811 0.0766829401 0.00870442949 -0.993945539 -0.131980419 -1.02010322 0.692116022 -0.542500317
0.543902814 -0.598463237 0.660995007 -0.602788448 0.490823656 -0.537853897 0.933816373 0.39248383 0.806199908
0.259876788 -0.420692295 -0.590578794 -0.490499914 -0.625279069 0.175497487 -0.094145298 0.0128034689
-0.34386158 0.0339907557 -0.226422295 0.108665295 -0.222852901 1.44313097 -0.00200882368 0.90266341
-0.476756692 0.422871679 -0.836092353 -0.335942805 -1.38204396 0.677695334 -0.701240301 -0.015035837
-1.18983555 1.41442072 0.0850759 0.543055773 -0.529261529 1.06075549 0.451442063 0.592359543 -0.126587629
0.114170276 -0.156076044 -0.551455617 -0.833995879 0.0985084772 -0.192740381 -0.502028286 -0.853231728
0.775450349 0.73182869 -0.0260754321 -0.0359482057 1.4916724 -0.143218756 1.54978502 0.230920672 -0.109014928
-1.396191 -0.128001839 -1.05026615 0.490095735 -0.923399448 0.467921883 -0.657467246 0.815611839 -0.497886598
0.630393088 -0.367951751 0.882711411 0.108359985 1.16829109 0.484287709 -0.541256964 -0.890507817 -0.407397926
-0.88828361 -0.114523068 -0.672031999 0.0423823483 -0.456427068 0.086411953 -0.176608726 0.0559301414
-0.105245486 1.26723862 0.677460372 0.324853003 -0.375716239 0.273640633 -0.526709378 -0.605606139 -1.27197242
1.15639961 0.0332801268 0.181678578 -0.765294611 0.955922604 -0.325710475 0.0458228625 -0.953894198
0.736199498 1.72561216 -0.536651134 0.371007413 -0.414417386 0.340325207 -1.34180367 -0.609455764 0.505743802
1.10185778 -0.618680239 -0.202894717 0.0257628206 0.366513491 -0.869167864 -0.320331872 0.932352901
0.220079467 0.688622415 0.0909417644 0.202911258 -0.717899621 -0.161726832 -0.725351036 0.775929451
-0.516855955 0.365193039 -0.638600945 0.781536162 -0.655189335 0.465055197 -0.557380497 0.133201331
0.973139465 -0.0609172471 0.90226078 -0.773215234 -0.121984184 -1.00781143 -0.160383135 -0.213276938
0.208853632 -0.564547539 0.0823648199 -0.333047003 0.0279042795 -0.438352525 0.00804285984 0.993320763
0.133663669 0.383322895 -0.386514157 0.687323272 -0.455073088 -0.175088108 -1.14825964 0.540605307
-0.806651533 -0.364403367 -1.47453642 1.96663296 0.331785947 0.838927567 -0.600037396 0.383569449 1.02341735
-0.260436594 0.487814814 -0.129965648 0.339036256 -1.00755584 -0.368251204 -0.132930338 0.174805745
-0.994247913 -0.654006183 0.945637822 0.934081793 -0.0731038377 0.0344343893 0.934416413 -0.0843157023
1.01728904 0.269143105 0.183402538 -1.02302969 0.0217342172 -0.846143782 0.376672506 -1.0983777 0.133533508
-0.95846355 1.41402745 -0.393723637 0.816374302 -0.479821116 0.151736215 0.801653504 0.337513268 0.989016056
-0.886984587 -0.390844107 -0.846125245 -0.237291589 -0.538781583 -0.331542224 -0.638606489 -0.216916382
0.241794243 0.0449015163 -0.11751619 0.0880546719 1.52714038 0.57461375 0.864886045 -0.381894678 -0.0457176343
-0.941010475 -0.507484198 -1.32522726 1.08369863 0.0742801353 0.456779748 -0.609752119 0.409636617
-0.548756659 0.27333951 -0.616878808 1.60863876 1.11433697 0.35738036 -0.201616675 -0.141694188 -0.388836205
-0.807683766 -1.09998488 0.981063783 0.616685808 -0.142838567 -0.481159538 0.0603912696 -0.180578455
-0.273485899 -0.473721683 0.73027432 -0.353944421 1.83241665 0.586438954 -0.693087995 -1.505584 0.287261546
-0.577412128 0.0866778269 -1.00423479 0.964916527 -0.11765074 -0.044112362 -1.13608396 0.996533275 0.118538812
0.515545428 -0.0519693457 1.38309491 0.65937984 -0.867731392 -1.08150291 -0.170571938 -0.416926801
-0.229086354 -0.630093336 0.357386738 -0.0700649098 -0.485656887 -0.761542499 0.450994194 0.0486266725
1.04118276 -0.173397914 1.34967327 0.0953649059 -0.194553614 -1.14386237 -0.0605685487 -1.0766319 0.366460204
-0.715322852 0.442072392 -0.733706892 0.841835141 -0.1731444 0.651399672 -0.322183937 0.779269099 0.276005685
1.02757168 0.270058036 -0.264214426 -0.503884852 -0.41862452 -0.726426005 0.142969027 -0.365927309
-0.104339108 -0.580817044 0.425972402 0.418321669 0.114050798 -0.112030603 0.489682347 -0.790636897 2.75193524
1.05167353 -1.17923975 -2.07128119 0.744008124 -0.499619007 -0.214336604 -1.44075227 1.6832931 0.286550224
-0.203954563 -1.33161545 1.40452802 0.177663624 0.299986273 -0.335567176 2.0703299 1.10485041 -1.28110504
-1.60776782 0.112763278 -0.534833193 -0.496108204 -1.19592845 0.927826405 0.106613994 -0.570612431
-0.763579369 0.578799427 0.244226322 1.19184935 0.899437368 0.283112526 -0.246322334 -0.124838285 -0.534881115
-0.547297418 -1.10337675 1.01775801 0.320865333 0.251498193 -0.593381763 0.429370999 -0.416993737 0.228071451
-0.732299209 0.758509636 1.92587304 -0.471642107 0.527499557 -0.681395769 0.436123818 -1.46088266 -0.569074392
0.316604257 1.30095232 -0.660923064 -0.029382037 -0.375014573 0.384196848 -0.855688572 -0.262588948
0.411692411 -0.0509502627 1.21253026 0.76895076 -0.557770073 -1.12952912 0.259576499 -0.474504203 0.0744420141
-0.800185978 0.766224444 -0.199327618 0.0103066759 -0.933924913 1.13000381 -0.0493650101 -0.135450006
0.909300387 0.41283375 1.32994163 -1.19587553 -0.291016072 -0.788112879 0.00608550105 -0.640740812 0.128570199
-0.223428667 0.331781477 -0.780444205 -0.184992105 -0.0397322476 0.262023836 0.677587748 0.153254032
0.802292585 0.224498972 0.113340385 -0.686262965 -0.0526406504 -0.9396227 0.308715612 -0.627077341 0.165309176
-0.893607795 1.44804156 0.118860021 1.0116818 -0.345491111 0.295101881 1.28085411 0.060307648 0.848072827
-0.537911773 0.298236638 -0.963321924 -0.303991258 -0.319409281 0.386199176 -0.684352636 -0.252595395
0.542066991 0.935346067 -0.130329594 0.00447200472 0.262676805 -0.365017205 2.01904964 1.11313295 -0.839239597
-1.65684795 0.696849644 -0.331877172 -0.323245525 -1.37088895 1.25028479 -0.0685397387 0.30864507 -0.935975075
1.70556414 0.118246146 -0.199697241 0.560489774 1.17648721 1.57966614 -1.51095653 -0.812174082 -0.428866953
0.0694308132 -0.942128062 -0.48568666 0.21345517 0.274207354 -0.539238393 -0.25478521 0.411034048 0.277164131
1.5107348 0.257240951 0.800824881 -0.682738721 0.533735871 -0.72982955 -0.352736056 -1.53033698 1.34350181
0.0235704388 0.355330676 -0.867114663 1.04458272 -0.286126524 0.152897716 -0.969474137 1.40748692 0.839978218
0.319433779 -0.275487661 0.304988086 -0.0631949827 -0.686693966 -1.03833735 0.850510597 0.500455022
-0.256782383 -0.505521357 0.389639229 0.288902402 -0.510955036 -0.580185175 1.6311878 0.0250602867 1.27684486
-0.243935347 0.317562461 -0.95603931 -0.0676891133 -1.02414811 0.959307671 -0.447918326 0.491263032
-0.669120312 0.751213133 -0.67685008 0.420248449 -0.651093483 1.0039947 0.290526211 0.738875926 -0.0562250987
-0.164692461 -0.536840856 -0.436424434 -0.744557261 0.298067182 -0.105329745 -0.0754241794 -0.392767042
-0.044068262 -0.109509826 -0.168684885 -0.140553311 1.77581978 -0.0313658193 0.966182053 -0.71033293
0.669120252 -0.708732188 -0.294020116 -1.4254446 0.723914266 -0.717103839 -0.123409711 -1.3629998 1.66936898
0.158876538 0.726786971 -0.585432351 1.21085286 0.339046955 0.43568626 -0.485294789 0.324092597 0.0728417709
-0.519772053 -0.776180804 0.130652204 -0.0755288601 -0.684109092 -0.958482146 0.892283201 0.915750384
-0.124841198 -0.0682054386 1.79887068 -0.19159995 1.40917647 -0.157273948 0.167633548 -1.18565953 -0.113238484
-1.09920549 0.583931923 -0.938917398 0.303948641 -0.979137838 1.2113235 -0.453845292 0.69366616 -0.542463481
1.00299799 -0.0684033707 0.988657415 -0.0399887897 -0.350055456 -0.590570807 -0.388241976 -0.689605474
-0.174691156 -0.570970356 -0.286276758 -0.646608829 0.214799568 -0.0370452292 -0.161613137 0.0181865469
1.23974824 0.46142596 0.260853946 -0.583728015 0.721757114 -0.443072617 -0.312879771 -1.33788228 1.27505338
-0.123324081 0.107045256 -1.23636782 1.46431911 -0.173222661 0.321925014 -1.10072458 0.692211151 1.42290306
-0.467729747 0.241142422 -0.129976496 0.38566193 -1.175174 -0.614813328 0.503983378 0.745314062 -0.716034472
-0.38036114 0.502242565 0.429646075 -0.591021776 -0.485565096 1.18886507 0.0724191442 0.672736228 -0.210665181
0.531519771 -0.718389869 0.0853227153 -0.860729396 0.833594084 -0.712557673 0.298416436 -1.0063684 1.22703719
-0.534739912 0.615665078 -0.694572806 0.258479118 0.825631201 -0.123172022 0.587865174 -0.482330889
-0.0918116271 -0.83526057 -0.307419479 -0.123859726 0.00672994182 -0.56742841 -0.329600394 0.0138003025
-0.0862174034 -0.310373813 -0.195312351 0.993851423 -0.135607839 0.114609256 -0.930630445 1.20639813
-0.260088295 0.229898944 -1.08110297 0.671789646 -1.02323663 -0.366940439 -1.94462729 2.40776634 0.473104775
1.13275731 -0.68050015 0.516274095 0.812973917 -0.484834105 0.0338070802 0.380950451 0.460004687 -0.649520636
-0.421252012 -0.106712423 -0.146328628 -1.17588246 -1.15592778 1.47337472 1.0894649 0.170031622 0.0114111677
0.946795285 -0.287196487 0.628789306 -0.343600303 0.836827874 -0.758066952 0.319583148 -0.848124743
0.487445712 -1.37536383 -0.0451995134 -1.42145002 1.78233433 -0.207143292 0.8703776 -0.653287172 0.103927188
0.505156875 0.0605953783 0.492989808 -0.246779621 -0.220059395 -0.544542134 -0.461305439 -0.508228123
-0.529215336 -0.823549271 -0.695701241 0.601680815 0.0467369966 -0.0106115574 0.0653084219 1.42001033
0.28302598 1.00277352 -0.406182319 0.257613301 -0.83754909 -0.308655292 -1.27085531 1.02070105 0.0154267009
0.470342606 -0.62051791 0.593006551 -0.445286781 0.274945557 -0.763871729 1.36806035 0.86917752 0.481418252
-0.24330309 0.034351252 -0.312676162 -0.650469661 -1.07461464 0.704639256 0.520226419 -0.137401029 -0.44096753
0.154841602 0.0924296901 -0.352646768 -0.492064744 0.877321541 -0.469161958 1.77561915 0.248207897
-0.450984061 -1.52371895 0.46963793 -0.603859246 0.13262181 -0.861186802 0.959652305 -0.221588761
-0.0319623165 -1.12581372 1.13922477 -0.107313596 0.659207523 -0.103191003 1.31834662 0.331767946 -0.669354856
-1.0287838 -0.0551205352 -0.393203616 -0.261027992 -0.50836134 0.286912292 -0.138193831 -0.537887216
-0.652012825 0.161061183 0.0126922652 1.26965964 -0.205361366 1.35956013 -0.262676477 0.0908670649
-0.881654382 -0.147504151 -1.04848397 0.470580548 -0.682924271 0.256699622 -0.91709131 1.19832671 -0.093928799
0.867628574 -0.425748825 1.02325451 0.21079351 0.846299052 -0.201970682 -0.0246298518 -0.163872197
-0.434835911 -0.734351039 0.0103581669 -0.221715331 -0.379531533 -0.769664288 0.588341236 0.652471483
0.00752332434 -0.165829703 0.703139603 -0.827464581 2.63791895 0.765163302 -0.876285493 -1.95567334
0.739842832 -0.477238774 -0.310110003 -1.45818126 1.33054912 -0.0535356812 0.0747768804 -1.20248187 1.72486973
0.125766173 0.397700578 -0.599545181 1.84098756 0.498777539 -1.01487052 -1.32323289 0.109755203 -0.321305066
-0.646204352 -1.07831955 0.467148066 -0.0367739275 -0.504445136 -0.631343365 0.666110337 0.184402362
1.03268993 0.614746273 0.414669693 -0.379661113 0.199539244 -0.520020783 -0.205111593 -1.05390763 0.945444584
-0.0187840983 0.268878877 -0.876900673 0.937083125 -0.294198841 0.450810432 -0.85826987 0.726500928 1.74474835
-0.376838595 0.408557653 -0.441382915 0.455688566 -1.23797691 -0.55976361 0.303579718 1.02897966 -0.725091696
-0.284723729 -0.0141742593 0.435305625 -0.696965516 -0.36138913 0.585384548 -0.228884563 1.16712451
0.294809788 -0.200859189 -1.08098781 0.620844126 -0.504372776 0.104219548 -1.01754057 0.786410809 -0.560908973
0.331991374 -0.935484827 1.40629423 -0.187281758 -0.118675143 0.736490309 0.322425723 0.827338755 -0.967244267
-0.264434576 -0.569754541 0.00741128763 -0.613486886 -0.10223534 -0.150637984 -0.0522448197 -0.553674996
-0.215274751 -0.0423217155 0.107035793 0.740469217 -0.0545922406 0.563693762 -0.312456638 0.663796544
-0.431588143 0.285510689 -0.848091543 0.387799531 -0.940113485 0.030200826 -1.33338428 1.90331054 0.245674431
1.16438973 -0.568792164 0.219216123 1.1021297 -0.14291361 0.406074435 -0.0167650357 0.489170343 -0.618319392
-0.36144346 -0.292443842 0.0957896262 -0.886425674 -0.807174206 0.99616164 1.21518302 -0.0975218043
0.176954418 0.170197874 -0.757612884 1.7613616 0.530504286 -0.17854166 -1.40336323 1.19930589 -0.235466659
-0.277112931 -1.63434291 1.15732706 -0.542812705 0.698827684 -0.993492484 1.88401031 0.0812200084 -0.315074652
0.292501986 0.915703058 1.00368786 -1.04585648 -0.642214 0.0494637378 0.16309379 -1.05285478 -0.862613678
-0.0100000454 -0.0471185856 -0.279557288 -0.109078415 0.475680321 0.406817794 1.43201673 0.615655363
-0.528476536 -1.41638601 1.48682499 0.264639884 0.274242818 -0.793540061 1.07607305 -0.129830658 -0.149484918
-1.05194664 1.01293218 0.668391466 -0.304285705 -0.492031962 0.379916459 0.173965022 -0.599615395 -0.667763472
0.208224729 -0.116572231 -0.287162006 -0.103987791 1.47660184 0.272204936 0.652950883 -0.664813042 0.78873682
-0.444636852 -0.314363241 -1.29695952 0.932265878 -0.383533806 -0.184670478 -1.30682003 1.56453109 0.246978775
0.28594467 -0.677467525 1.21725357 0.468845367 0.330026269 -0.274188638 0.356254518 0.048204951 -0.63792479
-0.745509326 0.300071031 -0.109553941 -0.682633221 -0.936590433 0.834336996 0.660131037 -0.211191848
-0.172296077 1.49374342 -0.0453859046 1.26186192 -0.083976388 0.172122762 -0.983229101 -0.0788857043
-0.980737209 0.556107998 -0.818206012 0.224636212 -0.81668061 1.03456295 -0.411438972 0.49205333 -0.399510652
0.780915856 0.0588388219 0.941746533 0.211809173 -0.4401021 -0.670123696 -0.478484809 -0.633639693
-0.201822892 -0.58780539 -0.294086248 -0.562096179 -0.00477753533 -0.107641272 -0.128029406 -0.181847051
1.21960783 0.208506897 0.0211192872 -0.674776018 1.12687433 -0.159420133 -0.214452937 -1.12738609 0.725910008
-0.752592862 -0.642421424 -1.62867653 2.29568601 0.531207204 0.625745058 -0.580828071 0.625236332 0.923123717
-0.382149637 0.167902946 0.221869856 0.420157462 -0.871885896 -0.521384954 -0.126096591 0.0339989737
-1.2114377 -1.13833058 1.24491513 1.19534814 -0.0842387155 -0.0992997736 0.962507546 -0.00972226262
0.607039213 -0.0316507705 0.461830914 -0.581690311 -0.0359939337 -0.732034922 0.318530202 -0.951900184
-0.130825922 -1.199615 1.37791383 -0.133947745 0.628100336 -0.369479358 0.0663660839 0.512049973 0.0229636617
0.818940043 -0.55251193 -0.391923577 -0.687931299 -0.0522795059 -0.584854305 -0.61101371 -0.850131571
-0.407223225 0.23938933 0.165785268 -0.142877892 0.13574627 0.726196229 0.431064337 -0.18727015 -0.891209662
0.244016677 -0.441096097 -0.265261471 -1.08592761 1.62719262 0.659221649 0.616245687 -0.288916379 -0.334578842
0.489561588 -1.27266848 -0.537436366 0.812764704 1.34372139 -0.374970913 0.154317185 -0.94704932 -0.329804987
0.117045946 0.489486992
    """,
    """
-0.282260358 -0.449561387 -0.360404193 0.0831835046 -0.656490743 -0.114989378 -0.71695441 0.118100896
-0.225420177 0.11902824 -0.0352178141 0.517876446 -0.857243955 0.182145938 -0.373699307 0.395067811
-0.377475172 0.413190573 0.030224897 0.607640982 -0.592745543 -0.13782759 0.311359972 0.575657308 -0.464713454
-0.496338546 -0.507792294 -0.484967083 -0.417052507 -0.087973997 -0.166463509 0.100347176 -0.519511461
-0.288452268 -0.665040731 -0.201647863 0.144486189 0.226198539 0.119279966 0.349684805 -0.43360734
-0.323199868 -0.126404926 -0.0653123781 -0.477001488 0.036051672 0.135782182 0.285414487 -0.61411047
0.0864479616 -0.244800523 0.195459589 0.00440586777 0.504337728 0.288278162 0.625341892 -0.388763487
-0.614885271 -0.235193163 -0.243567735 0.0509621464 0.0883727148 0.0919058099 0.310388207 -0.586015224
-0.483420819 -0.515744448 -0.272695243 0.807328939 0.519685328 0.635501385 0.579229712 -0.362978756
-0.361530006 0.297742218 0.192388788 -0.138637051 0.225570321 0.319008261 0.506681323 -0.597638369
-0.268466413 -0.177291423 -0.0877349824 0.464842319 0.66327703 0.595465422 0.683006406 -0.410941631
-0.369940966 -0.456601322 -0.324375898 -0.241016164 -0.153685242 -0.295201063 -0.0452810228 -0.331671983
-0.147035673 -0.537385106 -0.0930449739 0.162072152 0.186745808 -0.0281339325 0.155416757 -0.483180732
0.00524231 -0.24926956 0.0463976078 -0.360481769 0.224356562 -0.268566638 0.317499399 -0.418981642 0.644190669
-0.491389424 0.405479759 -0.134552315 0.738531351 -0.16655083 0.46435225 -0.323415846 -0.406193018
-0.355326951 -0.283560544 0.163548082 0.174058765 0.0758425817 0.206198335 -0.344618529 -0.194346413
-0.519485056 -0.276561469 0.7893067 0.662324071 0.424491465 0.450743794 -0.321917862 -0.0810505152
0.0353622586 0.194453672 -0.00337969302 0.435708135 0.18367739 0.451054096 -0.466715336 0.187019765
-0.391587526 0.150121272 0.30433929 0.844884157 0.138140559 0.665943682 -0.133753017 -0.259311527 -0.317464054
-0.127949983 -0.230448574 0.00787077378 -0.347768694 0.00529412739 -0.004593655 0.0646949336 0.0357012749
0.190713897 -0.270749569 0.573586047 -0.198663577 0.390359372 -0.185458601 0.405754298 -0.00036714715
0.416520864 -0.26604566 0.201401725 0.519414604 0.437713236 -0.443592936 -0.394784868 -0.244455114
-0.238617614 -0.367817819 -0.274213165 -0.108088285 -0.0125267673 -0.401635259 -0.149160087 -0.38441062
0.0130566563 -0.0453426875 0.00155261008 0.0256315749 0.261499286 -0.333123326 -0.17032674 0.201598957
0.0957522988 -0.493137449 -0.21193932 0.110554539 0.277972668 -0.364647865 0.227045402 -0.0683411285
0.329455346 -0.24115783 0.179675773 0.129636377 0.405931562 -0.369910181 -0.517832756 -0.017609803
-0.147487149 0.0062081106 0.0193486959 0.210595071 0.263047844 -0.371596664 -0.392653614 -0.261286795
-0.0895446986 0.426237017 0.308792919 0.467175752 0.415151209 -0.334920734 -0.383256793 0.456080854
0.330419093 -0.210738525 -0.0713777915 0.425216675 0.410866946 -0.517454386 -0.157136559 0.0784318745
0.173175886 0.0757698342 0.145433202 0.45914185 0.30853352 -0.349645853 -0.490337342 -0.252765745 -0.334282875
-0.177082986 -0.257285893 -0.124632843 -0.125733331 -0.233102858 -0.331947148 -0.405910105 -0.276070654
0.21977374 0.0889115855 0.279230624 0.15347515 -0.207734466 -0.286645949 0.192805678 -0.0278126989
-0.291003615 -0.175882638 0.123724982 0.120819107 -0.256802857 0.0632042214 -0.0978304148 -0.0147485808
0.161494896 0.273465097 0.359679937 0.367856443 -0.155015349 -0.532697856 -0.0735086352 -0.376145422
0.150893211 0.0286778063 0.187024698 0.129185244 -0.253887355 -0.477874726 -0.276794553 -0.429412037
0.862845182 0.343141496 0.749340951 0.317925781 -0.100989945 -0.366223156 0.441775829 0.0575746 0.0148399454
0.00810789503 0.525671005 0.29531157 -0.315813839 -0.323086023 0.000834398088 -0.11019215 0.484068513
0.403745204 0.793614268 0.392932624 -0.301902473 -0.306643456 -0.370504677 -0.0922036543 -0.342244834
-0.270077705 -0.276605546 -0.0213767067 -0.233108878 0.079475008 -0.294685066 0.158777282 -0.0851743072
0.0798670352 -0.271739572 0.117966622 -0.206258386 0.246957064 -0.0704874992 0.168033272 -0.538494289
-0.0640482903 -0.197152212 0.120160893 -0.201830178 0.736428738 -0.249661565 0.494873941 -0.369746089
0.429496527 -0.338010639 0.321035773 -0.223509818 -0.376508594 -0.0647290871 -0.0678496361 -0.0133022284
-0.0142331021 0.0347889736 0.136728719 -0.168542117 -0.0835994482 -0.29719615 0.0761502311 0.37918058
0.262100279 0.225460574 0.308960468 -0.262599796 -0.018387327 0.364223957 0.354156256 -0.143178016 0.123121157
0.156487554 0.31132409 -0.34106794 0.378011048 -0.114201292 0.48787275 -0.0535662323 0.396775305 0.0124435639
0.416227907 -0.105232395 -0.378471017 -0.287102968 -0.331660956 -0.169935226 -0.190956324 -0.312719733
-0.246376455 -0.0583284758 -0.0320762843 -0.446221858 -0.20532532 0.270239472 0.115530819 -0.0726739988
-0.000947284629 -0.167425931 -0.0144378524 -0.0126252864 -0.111603118 -0.336580127 0.120208897 -0.117096931
0.0124763045 -0.157246962 0.526510417 -0.257261306 0.217128292 -0.0450736471 0.545548618 -0.0728334635
0.206960291 0.00858877786 -0.342748404 -0.106098823 -0.355944872 0.237918183 0.019268414 0.0495781004
0.034247268 -0.00646007713 -0.214038134 -0.299961984 -0.323530555 0.83424288 0.470503896 0.48440358
0.232826501 -0.0523712076 -0.0498494022 0.181301251 0.0432694331 0.0892143846 0.224630252 0.280680984
0.229641035 -0.209591642 0.116032325 -0.204681575 0.0205100067 0.388295144 0.603435218 0.305283874 0.361257941
-0.318817228 -0.376291156 -0.108507998 -0.193291277 -0.532102704 -0.423330575 -0.0109275235 -0.157140389
-0.207612336 -0.0491482541 -0.177047104 0.0275800526 -0.173225582 -0.168246925 0.127609655 0.063378416
-0.0521054119 -0.150798395 0.238298103 0.0304745845 -0.455193341 -0.422973126 0.241938248 0.0757039264
-0.0584437214 0.279672682 0.139052123 0.32761839 -0.244507357 -0.0498437397 0.273750067 0.22596094
-0.220064327 -0.567477226 0.402794689 0.205474764 -0.206752315 -0.254579246 0.223887563 0.0791596845
-0.308294147 -0.337554961 0.0923169106 0.139532954 0.402901649 0.0544653051 0.486164361 0.234335423
-0.269981295 -0.576501071 1.17776275 0.624616444 -0.39606607 -0.636702895 0.596757293 0.25608936 -0.30455029
-0.3033126 0.681976795 0.511352122 -0.0800036266 -0.217038885 0.666195095 0.332105279 -0.0982582718
-0.513839006 -0.0168200694 -0.279724061 -0.247281864 -0.478569686 -0.0733628348 -0.287150651 -0.183257714
-0.275855899 -0.223912597 -0.274822652 0.256009758 -0.145109013 0.25795114 -0.042953819 0.011636354
-0.301487744 0.454938382 -0.0471831411 -0.332557529 -0.486075491 0.252372861 0.000388713466 -0.0473295636
-0.0593536459 0.208386794 0.0410705842 0.0858571827 0.0150776245 0.48292762 0.153802305 -0.0211264361
-0.564626753 0.271348625 -0.240477294 0.0892118663 -0.248588681 0.239605978 -0.044885505 -0.0626251251
-0.472313762 -0.014554644 -0.333331615 0.78418839 0.181454897 0.740703344 0.159356937 -0.0346947573
-0.56604743 1.03274655 0.27024588 -0.095829837 -0.368410349 0.719355822 0.229541957 -0.244848132 -0.408666611
0.520950973 -0.0189162027 0.374307066 -0.0178472754 0.839635372 0.280365378 -0.0324280895 -0.135590702
-0.229630202 -0.166226417 -0.463561714 -0.460662693 -0.295934439 -0.283131063 -0.0244210847 0.208196983
-0.234918177 0.121354669 -0.177168027 -0.175198227 -0.222241879 -0.0115131568 0.0433497541 0.169076025
0.144872606 0.149086952 -0.498642474 -0.253981024 -0.103067867 -0.0400737524 0.00175077503 0.759128273
-0.0354176871 0.542764843 -0.29531768 0.185103104 -0.0867907032 0.172518507 -0.183263659 -0.400464296
0.269765228 0.197496206 -0.152888 -0.286760986 -0.00956594106 -0.0151942847 -0.0559187718 -0.0835327432
0.0874808654 0.284845769 0.248465613 0.0883722678 0.229068324 0.131249428 -0.178047091 -0.252689153
0.929136038 0.667129934 -0.433771521 -0.412480384 0.288902581 0.104805633 -0.246633291 0.259699345 0.440098107
0.706687272 -0.255977094 -0.0390682071 0.151392892 0.31018582 -0.0302506462 -0.285939574 -0.142524287
-0.270730793 -0.232279137 -0.397131741 -0.258925945 -0.403577387 0.0066374396 -0.044525858 -0.223250911
-0.137951419 0.190967843 -0.0655331537 0.0366527252 -0.0401368961 0.0855074599 0.00342894555 0.266344905
0.0322277062 -0.343083948 -0.172697932 -0.0222308654 -0.142164871 0.0758387893 0.434537351 -0.00381195359
0.22058171 -0.113927633 0.121089399 0.110828921 0.119405665 0.0514903218 -0.346637875 0.170326516 -0.158972591
0.147119686 -0.0966556519 0.0644826144 -0.123025842 0.077654101 -0.132545322 -0.124343656 -0.18805635
0.691749573 0.157058612 0.35943377 0.0831447914 0.0466914363 -0.24205105 0.673768342 0.208381131
-0.00124037068 -0.12642993 0.411014795 0.0397171453 -0.0728262663 0.0897569209 0.33295083 0.237064824
0.236203417 0.282008618 0.519204915 0.205856681 -0.332360387 -0.280806869 -0.151845396 -0.267505616
-0.170014337 -0.233797461 -0.198747635 -0.155693367 -0.119863361 0.0388482288 -0.334695876 -0.0271427687
0.0746989027 0.0643284395 -0.00560494559 -0.00350022363 -0.0391616635 -0.0512551181 0.09896072 -0.00264629559
-0.227828145 -0.0915083066 0.105427347 -0.000980251934 -0.0846792907 0.420198441 -0.0851073116 0.214740679
-0.152114838 0.287370861 -0.0211970154 0.128592312 -0.0604426302 -0.384223998 -0.00574829336 -0.266637802
0.198095798 0.0998776853 0.178691655 -0.00695951609 0.013987625 -0.266349554 -0.249142498 -0.305659026
0.644822657 0.252037853 0.493560702 0.0962342247 -0.02565342 -0.289912909 0.408958673 0.0415590666
0.0739858672 0.0151880011 0.386058092 0.0981149897 -0.297393203 0.0492774397 -0.050748542 0.00213486305
0.204302564 0.191734701 0.278220564 0.0471335873 0.101362526 -0.371115804 -0.126421377 -0.534061193
-0.0184616409 -0.192099199 -0.170153439 -0.422362745 0.0821115151 -0.255722702 -0.371541113 -0.413169831
0.558449268 0.0978366435 0.189702898 -0.109209731 0.102432556 -0.154098392 0.255529702 -0.241179094
-0.105463497 -0.115130678 -0.0314776488 -0.22244361 -0.0101011926 0.251543671 -0.122733667 -0.127957463
0.238987893 0.258603454 0.151684031 0.0168172177 0.234067127 -0.455228388 0.0264781751 -0.457368106
0.339535356 0.00895752572 0.087191835 -0.14935936 0.0553319491 -0.376888067 -0.303458661 -0.711173892
1.1398983 0.287382782 0.768516123 0.0485656224 0.282114744 -0.225866646 0.416080981 -0.198540449 0.224271074
0.0765312314 0.236277372 -0.0428373739 -0.0730023161 -0.183228761 -0.110935383 -0.46233204 0.747761309
0.288312167 0.634714067 0.0909382403 -0.0463201925 -0.161006808 -0.281098157 -0.229674518 -0.0645841286
-0.249788851 -0.322535366 -0.337844908 0.0467713028 0.174694762 -0.332266122 -0.0351995043 0.0697987974
0.0482987985 -0.303823382 -0.101485975 0.0122004608 0.319143206 -0.0372038595 0.0476849191 -0.291095614
0.055073563 -0.27774027 -0.118499823 -0.0155130867 0.800769627 -0.281136394 0.271407694 -0.252035409
0.455436915 -0.423496723 0.0385499671 0.0153824156 -0.280553192 -0.166915655 -0.27219215 0.32431221
0.0698702559 -0.00322438614 -0.147755012 0.140736863 0.0865089074 -0.190814093 -0.123487204 0.530166805
0.252818793 0.124764577 0.0235567484 0.00535979215 0.0434983112 0.251141131 0.0690500364 0.0556729585
0.193674326 0.018756194 0.0446729213 -0.013857197 0.504555583 -0.142481431 0.0987437814 0.0801823139
0.462360173 -0.13637501 0.0574422665 0.227141157 -0.262497693 -0.292450279 -0.553842843 0.136737406
-0.224019453 -0.339207828 -0.575152755 0.255439013 0.1251221 -0.440894902 -0.311744422 0.362388164
0.0697327405 -0.305031091 -0.365240037 0.0938775316 0.147216558 -0.0812720805 -0.26190725 -0.103542477
0.0384117775 -0.270495296 -0.258967519 0.238089114 0.682851434 -0.328632385 -0.0165044107 0.0663930178
0.436347723 -0.353655815 -0.0840812102 0.273144305 -0.303160787 -0.169568509 -0.630927444 0.471935838
0.0987683684 -0.0255946033 -0.253279209 0.205966413 -0.0913010687 -0.344226539 -0.528509676 0.935665488
0.417673111 0.237482443 -0.044868242 0.164988503 0.0201705396 0.129397765 -0.184763849 0.256559461 0.324943274
0.0947156325 -0.0469187014 0.0392874256 0.346164316 -0.253713846 -0.179887518 0.592412472 0.536487877
-0.0692772195 0.0385635979 0.0690552741 -0.378286928 -0.0677950829 -0.356452435 -0.23714973 -0.426710933
-0.0873110592 -0.326375991 0.0686208978 0.0958153009 -0.158964679 -0.0593419969 -0.00923347939 -0.156820178
-0.0333845913 -0.117072523 0.1338173 -0.117578208 0.29182741 -0.102278233 -0.267186105 -0.465807676
0.168290541 -0.18792142 0.157101691 0.326058745 0.177366182 0.16607663 -0.152573109 -0.0646065176 0.114354514
-0.0292167664 0.10479027 -0.427562326 0.354844064 -0.116599247 0.154194817 -0.297580034 0.140411779
-0.173405081 0.0470953099 -0.209238052 0.0601991937 -0.117428757 0.516336441 0.0361825898 0.406648576
-0.070660159 0.0334939845 -0.420131326 0.951834261 0.334695816 -0.149552092 -0.509408116 0.525478184
-0.00185011665 0.00420500338 -0.129348099 0.550700009 0.280367762 0.0251725465 -0.203412667 0.360390455
0.00994380843 0.206509441 -0.40904057 0.0917549953 -0.443900526 -0.0933107808 -0.476894557 -0.154099569
-0.599172652 0.0476388521 -0.167391196 -0.197318494 -0.480866969 0.426184595 -0.156238198 0.247288287
-0.319393367 0.305302799 -0.267889231 0.3920151 -0.252129793 -0.0958895087 -0.460554779 0.039301686
-0.41121614 0.181514978 0.137469783 0.08918681 -0.160656109 0.240960374 -0.0702690855 0.352647573 -0.112489209
0.334697872 -0.455817312 0.234520957 -0.470851451 0.256232053 -0.259882599 0.0793162957 -0.356496453
0.20795612 -0.398110002 -0.154667035 -0.562274039 0.976903141 0.260572851 0.645138919 -0.252135754 0.356812686
-0.493268162 0.905059993 -0.0637619719 0.116144083 -0.432277471 0.623220325 -0.26822862 -0.0272735152
-0.273712754 0.398422658 -0.180815786 0.501350522 -0.1288836 0.757398784 0.0409200154 0.161441222
-0.0940929353 -0.0949529186 -0.282997549 -0.245381713 -0.511384666 -0.338881969 -0.561139464 0.202287093
0.217780799 -0.123047791 0.0194717292 -0.0597082376 -0.130712509 -0.358956069 -0.297921807 0.173679575
0.254048556 0.152230516 0.0503946505 -0.320450604 -0.336428404 -0.151654467 -0.221253306 0.280457497
0.708220184 -0.0562398881 0.385595649 -0.248449638 0.16422981 -0.305739343 -0.0670734346 0.153541848
-0.288526237 0.205114096 -0.133101061 0.165225416 -0.310748249 -0.112873532 -0.357135147 0.247310668
0.0688149929 -0.0329536051 0.0514199957 0.354103178 0.0102143195 0.0569594093 -0.187305778 0.0870457143
-0.119457379 0.7630198 0.307311535 -0.172207072 -0.268659115 0.162625089 -0.255316556 -0.0137542952
0.253677577 0.228938296 0.458066046 -0.0647880659 0.138123319 -0.0480173081 -0.0820742697 0.263809979
-0.235553399 -0.121492922 -0.5271824 0.0100591518 -0.465330392 -0.367223352 -0.644189596 0.334556997
0.119318821 -0.250701845 -0.256819308 0.179619581 -0.103400879 -0.202400595 -0.368012011 0.318695813
0.108210854 0.219410107 -0.133942381 -0.11819052 -0.31827125 -0.0871349424 -0.347298563 0.298641086
0.551244378 -0.0426589958 0.0569812059 -0.0630032942 0.0193292126 -0.1392515 -0.0946853161 0.44299826
-0.325087279 0.115488522 -0.455079913 0.350131452 -0.0836867988 0.0138027053 -0.473004311 0.347888529
-0.0793320462 -0.188593313 -0.35922721 0.81553793 0.148386419 0.153029993 -0.328347564 0.300872743
-0.194643274 0.579173326 0.0487521775 0.0737428144 -0.141444311 0.247196555 -0.0853131786 0.160366565
0.300571024 0.166976467 0.0371413007 0.321367145 0.335214227 0.289394051 -0.0251341313 -0.0367958359
-0.121562488 -0.242781147 -0.289020866 0.255257308 0.216561228 -0.209160939 -0.0402338319 0.111460768
0.0257267784 -0.238900229 -0.23425661 0.183154762 0.527899086 0.0229121093 0.158685416 -0.129354805
0.197343707 -0.237179354 -0.172229856 0.0328278504 -0.00286350702 0.0516205914 -0.0932175592 0.369983494
-0.209249124 -0.105487257 -0.535719633 0.0356788598 -0.23428452 -0.277165055 -0.671317756 0.309896946
0.0136225941 -0.368460596 -0.323575109 0.394886822 0.01525083 -0.133075505 -0.48991996 0.332480997
-0.0157225206 0.269478351 -0.245201305 -0.114312708 -0.293614835 -0.0860787407 -0.446114987 0.263629973
0.380855292 -0.077274479 -0.0971392095 0.13139607 0.110834099 -0.0262393672 -0.36382398 0.375580788
-0.299034774 0.0959924087 -0.606383979 0.296748251 -0.0253713764 -0.0426982045 -0.3512007 0.191607296
-0.18655318 -0.256333619 -0.631450117 0.981499434 0.311673164 0.452532172 -0.343020022 0.400404334
-0.174958855 0.42568621 -0.222908139 0.276275754 -0.212026641 0.174521893 -0.184034556 0.18189764 -0.176945314
0.0158048477 -0.389622837 0.642726421 0.161175117 0.402024925 -0.229679346 0.461018234 -0.0707629025
-0.286737889 -0.483707786 0.0670501813 -0.333355576 -0.572959185 -0.758671701 0.484099358 0.296101838
-0.337593645 -0.2920762 0.328185499 0.00158686365 -0.520032585 -0.681254447 0.368489206 0.243450671
0.0802553445 -0.286973447 -0.118131198 -0.137078807 -0.429455578 -0.57453841 0.309791356 0.75899756
-0.265143782 -0.0474050604 -0.00160359021 0.330603331 -0.539090216 -0.274168551 0.599792421 -0.112474672
-0.0500192754 -0.485622853 0.465405256 -0.177843079 -0.276998371 -0.56099081 0.445851773 0.0392889529
-0.380450696 -0.512644172 0.765274405 0.268068999 0.0286525246 -0.275476515 0.425270557 0.0660480112
0.234043345 -0.214759588 0.201557741 0.178260505 -0.191297606 -0.367345065 0.24736011 0.399408937 -0.202596709
-0.209839821 0.324530393 0.466326714 -0.37311852 0.169831142 0.476570427 -0.0517700762 -0.624669552
-0.841169178 0.677365601 0.273131728 -0.194429353 -0.228019103 0.197322741 -0.26134187 -0.572586238
-0.712605596 0.544916868 0.648498356 0.0964419171 0.0493220985 -0.166272789 -0.125199646 -0.253192723
-0.372186273 0.143985897 0.0827615485 0.113892309 0.0929269493
    """,
    """
-1.30974007 -0.694600105 -0.221692547 0.238421604 -0.709859192 -0.224480808 -0.244147778 0.0258584917
-0.166952446 0.267558455 0.11888288 0.408484787 -0.129292503 0.0758116394 -0.00490947068 0.269124061
0.0315266661 0.333964884 0.0201075599 0.3440651 0.00990518183 -0.0382740721 0.0138323056 -0.0356605537
-0.916172802 -0.497219115 -0.537691653 -0.26050669 -0.422880918 -0.118088856 -0.123702221 0.105776891
-0.306222945 -0.0659507513 -0.133810252 -0.0208540261 0.0428937562 0.308851004 0.0810243338 0.144580334
-0.282410562 -0.103887215 -0.0261081196 0.175951019 -0.0560802221 0.0391401276 0.0356039926 0.167069674
0.0697995722 0.222722545 0.0834376737 0.109757364 0.14155446 0.197755903 0.0374590568 0.0553213209
-0.358596355 -0.213532016 -0.0182318781 -0.0938790739 -0.0219760928 0.0411475413 0.370056659 0.190286353
0.0635719448 0.0269021653 0.114338428 -0.113833785 0.24697794 0.209115177 0.269420445 0.0738582835
0.0611567497 0.000951050897 0.139249951 0.0162654631 0.102187708 -0.07334885 0.295890152 0.0190325715
0.192748517 0.0109109329 0.0124049736 -0.16468747 0.0893199444 -0.122513123 -0.0648143739 -0.388758659
-0.461628795 -0.391413987 -0.414929301 -0.258535415 -0.272811711 -0.0966051444 -0.223408386 -0.0837287158
0.0312409569 0.134021297 -0.0465286151 -0.12098933 0.124482714 0.298814952 -0.139971554 -0.0783859268
-0.0485580452 0.100075178 -0.0368225574 0.12207073 0.0234321542 0.0472704023 -0.0459483117 -0.125556141
0.339002103 0.239394575 0.099163048 -0.010035296 0.166609168 0.112629347 -0.140963927 -0.326967984
0.0812000483 0.111604251 -0.0073006358 -0.112939075 0.185571969 0.0727502629 0.101563849 -0.0980267674
0.339396119 0.207531407 0.103846662 -0.224065319 0.268040478 0.0476896092 -0.0288666748 -0.268604815
0.381515652 0.137793407 0.186200216 -0.000787989236 0.243876368 -0.0469704494 0.0877445415 -0.2135939
0.419516891 0.0857977942 -0.0373821668 -0.364437848 0.0786872357 -0.221509963 -0.301061511 -0.751443088
-0.350831926 -0.217279315 -0.20858933 -0.230254278 0.275029361 0.208288088 0.0886147395 -0.180843592
0.0694128349 0.0867263526 -0.24637486 -0.45632866 0.466870874 0.117379293 0.200859398 -0.165346727
0.0851865932 -0.211039171 -0.299896628 -0.705384791 0.553816617 -0.0160207842 -0.606711447 -1.27817309
-1.30822074 -0.684273779 -0.768178582 -0.153798074 -0.811406076 -0.21885483 -0.321583539 0.258079082
-0.62162596 -0.216564149 -0.285810083 0.0214686375 -0.200685784 0.274264157 0.0223374907 0.340365201
-0.776873708 -0.0951206908 -0.228347868 0.314437509 -0.388940811 0.0130849835 -0.0475474261 0.353750676
-0.244834185 0.0613986291 0.0679850951 0.325645149 -0.0501480736 0.311685354 -0.0529574789 0.324953377
-0.74587369 -0.226927727 -0.190671712 0.0902832448 -0.235161468 -0.0232070461 0.265919447 0.396071494
-0.172392219 0.0598632507 0.0299278125 0.058742132 0.0705098137 0.226389691 0.247832626 0.347683012
-0.272725493 -0.0180069152 0.103063323 0.311369389 -0.0299735386 0.0567022078 0.226557523 0.408517599
-0.0711092576 0.0556843095 -0.0177310035 0.105762817 -0.0539797321 0.0164567791 -0.0200248454 -0.00639502192
-1.00152647 -0.623348415 -0.47238338 -0.222830042 -0.446822971 -0.104351595 -0.150968626 0.0978904441
-0.288958222 -0.0579254143 -0.139482841 -0.0246769972 -0.0159060061 0.282710254 0.0701990277 0.193576708
-0.43779701 -0.131424472 -0.130594924 0.164689094 -0.113338053 0.064927645 -0.000451033789 0.20898138
0.0117657129 0.200597838 0.128762066 0.187797308 0.150598109 0.217983246 0.0336389095 0.198180988 -0.31656906
-0.189612269 -0.0399254337 -0.105023861 -0.069581002 0.0432787612 0.260888964 0.228480354 0.0344293565
0.0919323489 0.0973618478 -0.0399365425 0.183147281 0.225517407 0.204218581 0.0651524588 0.0560822003
0.0203328896 0.122148253 0.0467103645 0.0867147967 -0.0589247383 0.296650052 0.0257267822 0.183915287
0.0122332256 0.0353534147 -0.124101564 0.0617252067 -0.134291038 -0.15834415 -0.432329357 -0.906785905
-0.459050834 -0.548941851 -0.0919357836 -0.592342138 -0.193526745 -0.278200328 0.0364129171 -0.334861219
0.000362241815 -0.204272091 0.0600680858 -0.0951275229 0.338484347 -0.11525666 0.152973905 -0.345295697
0.1148073 -0.0675503016 0.353206933 -0.166103557 0.0719295591 -0.115486525 0.147472098 0.0498685874
0.268726468 0.0909544975 0.226848811 -0.0095793074 0.222969353 -0.168929636 0.0753366798 -0.332803786
-0.000640749 -0.061982397 0.0441421419 -0.0592586324 0.0713235736 0.0702802017 0.19831647 0.0681637302
0.173884884 0.0329987966 -0.0251026675 0.0536599569 0.197377622 -0.0667464137 0.0657600835 0.0669651181
0.184341654 0.154245436 0.217421189 0.0978892818 0.0134541746 0.0888759494 0.0846197903 0.175418615
0.122538112 0.0262660533 -0.114795126 -0.00703867525 -0.0877278596 -0.287996024 -0.334710151 -0.59052074
-0.397883743 -0.454716742 -0.247563899 -0.281104326 -0.0546280593 -0.247154593 -0.0715443417 -0.0272883046
0.0773500726 -0.134720057 -0.055195611 0.0979270861 0.308675975 -0.132767513 -0.0654435307 -0.0689635351
0.0893771648 -0.0132301571 0.142204449 0.0197652746 0.0505758636 -0.0938854516 -0.03975375 0.260649323
0.28467223 0.0923608094 -0.0174401551 0.124711044 0.0864296854 -0.190921858 -0.292840272 0.0487085357
0.0298252963 0.00236272393 -0.113433592 0.109052673 0.0789789185 0.110329039 -0.0658783838 0.362703264
0.203400597 0.071038112 -0.16730915 0.214446798 0.0572394915 -0.111319281 -0.240886509 0.317464292 0.208156958
0.154039159 -0.0751196072 0.23290509 -0.075963594 0.0408599786 -0.254271448 0.450186312 0.0866276026
-0.0151642496 -0.276968837 0.0699215233 -0.23149465 -0.438638031 -0.708750665 -0.996458352 -0.48454082
-0.444724768 -0.109188721 -0.539725542 -0.16472663 -0.198129222 0.0862012058 -0.321657836 -0.0441905819
-0.0633761287 0.0856997967 -0.224863261 0.130015954 -0.0106997043 0.112630807 -0.32974717 -0.0160410032
-0.0853738561 0.356691539 -0.251031905 -0.0974727049 -0.0159020759 0.172085822 0.0589210466 0.163391411
0.157018647 0.2363379 -0.0529422611 0.000541812275 -0.0943959728 0.0879877806 -0.336311966 -0.0921002552
0.0814091936 0.0904475376 -0.0979114994 -0.0788260549 0.160561457 0.176880181 0.0874093547 0.158712015
0.174772337 0.193565369 0.0694986731 0.121061042 0.16139172 0.0771942884 0.0661111996 0.0593189113 0.221125081
0.260661393 -0.00397480326 -0.0539728887 0.13155967 0.0399513058 0.163536817 0.0810232237 0.0740558431
-0.0285824612 -0.018818723 -0.170630023 -0.103884205 -0.327979714 -0.647979915 -0.398377568 -0.326064676
-0.164833546 -0.369425058 -0.239795387 -0.161505997 -0.049133081 -0.0766876414 -0.0270125885 -0.0043879617
-0.0757158846 0.0583916977 0.172722474 -0.0990520865 -0.0752383769 0.0323193036 0.0224647131 0.0835964084
0.264781624 -0.0674490407 -0.08711721 -0.00320683978 -0.0781843215 0.336390883 0.186619118 0.187214017
0.093123585 0.143251777 -0.0272945166 -0.164384633 -0.254779905 -0.011312387 -0.106990322 0.117208235
-0.053935267 0.00803625863 -0.0432961062 0.239385456 -0.0577937476 0.282074779 0.12173073 0.300983429
-0.166204289 0.208321542 -0.00611018017 0.0769410655 -0.36090523 0.264647514 0.102260597 0.309431911
-0.0668581873 0.0546449982 -0.212167561 0.1218215 -0.333035588 0.401673406 0.0430462621 0.0507022552
-0.351607025 0.0143101122 -0.212841183 -0.309200048 -0.72910279 -0.637687564 -0.279996365 -0.418309122
-0.0612308048 -0.392292887 -0.226780772 -0.32313627 -0.0860661939 0.0694655478 0.222853377 0.0235632528
0.117659822 -0.0920658186 0.182265818 -0.213823408 -0.134231687 0.030239176 0.171853811 -0.0108317528
0.278766841 -0.110716358 -0.0988958701 -0.116258591 -0.126031324 0.230997443 0.262544572 0.215791687
0.199570522 0.0504845418 -0.0165284257 -0.344032317 -0.285631806 -0.0652880892 0.105749555 0.0163785592
0.023870917 -0.0450938493 -0.0641998127 0.0354896188 -0.073856473 0.355376989 0.243246734 0.12902303
-0.0522426218 0.17826879 0.0642487928 -0.0844865665 -0.269853443 0.282300264 0.284051895 0.174774125
0.202339947 0.0252229068 -0.212557256 -0.0211101975 -0.299612224 0.434943497 0.232595026 0.0110512841
-0.190363497 -0.070583716 -0.369862407 -0.415809363 -0.727873266 -0.367049724 -0.219867483 -0.26207462
-0.170569286 -0.206468806 -0.227591068 -0.275818378 -0.368300349 0.190347373 0.207026452 0.0223509613
-0.121714406 -0.0565008484 0.0345432274 -0.277813882 -0.422905833 0.268546849 0.112457402 0.0710186437
0.0373644941 0.00210315874 -0.259453923 -0.207773864 -0.46467033 0.523471415 0.214017212 0.169058576
-0.187052891 0.0191880874 -0.192494646 -0.505975008 -0.72609657 0.248470008 0.0814109594 0.0948521346
-0.238750294 0.0961533636 -0.135868371 -0.0911560953 -0.419523895 0.556925833 0.258555233 0.0575268008
-0.389145643 0.12357457 -0.153509557 -0.361928672 -0.763765693 0.532615066 0.0265262667 0.14736937
-0.267914891 0.162179962 -0.382422358 -0.0449043885 -0.865753233 0.571064532 0.0028280355 -0.100695945
-0.625475764 -0.0946711376 -0.712916017 -0.697457969 -1.18317461 -1.35458839 -0.842934966 -0.756653666
-0.0939737931 -0.851852596 -0.262768894 -0.198386893 0.227716535 -0.691996098 -0.20059073 -0.254314691
0.0957951024 -0.194188923 0.226985648 0.0429831967 0.380137712 -0.66504252 -0.133108109 -0.170004874
0.241980687 -0.269057602 0.0282123163 0.00075894763 0.427425385 -0.233314142 0.101613879 0.0345349312
0.322600245 -0.0371794924 0.300488651 0.0446052402 0.411962926 -0.697740555 -0.275682867 -0.182407156
0.0992422625 -0.337220311 -0.000783287862 0.330241829 0.461610079 -0.145270601 0.0501927845 0.0358460695
0.115602054 0.0398574285 0.289263964 0.229258999 0.337806642 -0.294749379 -0.0305386912 0.117291816
0.376174361 0.0185839776 0.0313725881 0.273120761 0.402381122 -0.0295269396 -0.00908300094 0.0532604493
0.183735639 -0.0274933614 0.00874388684 0.080044955 -0.0207363497 -1.05664265 -0.619085789 -0.522628725
-0.202535108 -0.554151833 -0.124093257 -0.15151526 0.068833597 -0.397225618 -0.0873249769 -0.101806425
-0.0210070033 0.0388876274 0.198527545 0.0884958357 0.20399043 -0.322415978 -0.219879717 -0.0274885818
0.209077924 -0.0948213562 -0.0312836841 0.0764888376 0.177015051 -0.00819128938 0.143317759 0.124287382
0.166160315 0.156068414 0.19197315 0.117130168 0.126412064 -0.281164646 -0.24650304 -0.032352291 -0.119957469
-0.0619269945 -0.0152124912 0.376095891 0.200487971 0.021303378 0.0196442995 0.099799782 -0.0540405773
0.213819638 0.249114677 0.218087032 0.11653702 0.0683188513 -0.0259849504 0.162098974 0.126110271 0.127767533
-0.0655733049 0.305442631 0.0526803359 0.16571334 -0.000754867506 0.0538297296 -0.142471775 0.0238142516
-0.155155286 -0.027063204 -0.293047726 -0.957540452 -0.458969444 -0.597487211 -0.0934038758 -0.642516494
-0.155097872 -0.278411299 0.0911799297 -0.299540907 -0.0177594777 -0.195663944 0.056021411 -0.170500219
0.320825666 -0.142805055 0.196399838 -0.388902873 0.0496299677 -0.0612889268 0.351339132 -0.208728909
0.00808358938 -0.0644266903 0.230441958 0.0954995602 0.255125076 0.116558917 0.238128841 0.0209389385
0.18422094 -0.0587169006 0.100640692 -0.388331264 -0.0749358907 -0.124331415 0.0930102021 -0.139203951
0.0785113648 0.17233409 0.172899112 0.00220905431 0.171823025 0.0834612995 0.032904245 0.0766748637
0.231180385 0.0297322385 0.120270081 0.0425349548 0.175756216 0.203461856 0.273949921 -0.00288540404
-0.00922770333 0.173940226 0.163800985 0.171880797 0.114538647 0.0565255806 0.099529162 -0.0131142577
-0.0592937097 -0.17746307 -0.381008416 -0.683648229 -0.315307468 -0.452931464 -0.200810254 -0.337982595
-0.143292636 -0.275140762 -0.100573227 -0.0797749981 0.0933381915 -0.0965079293 -0.0921386257 0.0614195503
0.31539017 -0.123363443 -0.0148231536 -0.0910142958 0.10047131 -0.0423750468 0.173192635 0.00473009376
-0.0249066297 -0.0652351677 -0.0951143876 0.269289464 0.255928129 0.202924028 0.0636552572 0.120183565
0.0996897519 -0.196891174 -0.340965867 -0.108787544 -0.0567706749 -0.0016558792 -0.0837750956 0.0548298135
0.0686222687 0.188296765 -0.0587502457 0.256584585 0.228293166 0.123348579 -0.1276775 0.147329539 0.115894623
-0.0738431364 -0.175868466 0.322910309 0.130631536 0.153121918 -0.0212302394 0.214924246 -0.130767316
0.0334622525 -0.143012881 0.339697242 0.109918758 0.081227757 -0.241292402 0.0583143011 -0.262685478
-0.268920302 -0.748720706 -0.932809353 -0.50003624 -0.453181475 -0.108867049 -0.614459932 -0.314608783
-0.142706528 0.110763296 -0.375634611 0.00573695777 -0.105193667 0.0564753115 -0.140431896 0.218163282
-0.0146762803 0.0999349728 -0.29965055 -0.0397078283 -0.00490970397 0.347711116 -0.179873973 -0.10628891
-0.00741495704 0.19029732 0.0903474092 0.112033017 0.188996032 0.287268877 -0.0335123688 0.0269778967
-0.0889190808 0.0223813411 -0.321836829 -0.12244454 0.0978711993 0.119850345 -0.111347906 -0.115938194
0.258593142 0.180786982 0.0442551933 0.175888985 0.182267338 0.122807212 0.099115409 0.104930148 0.193016231
0.0617368929 0.0314867571 0.0601988845 0.261089146 0.254901975 0.0746936649 -0.125685573 0.210294887
0.168283388 0.144071698 0.0201944504 0.119233906 0.0159131829 -0.0320326611 -0.258478105 -0.04643308
-0.36161536 -0.649916172 -0.449705333 -0.2199682 -0.176437944 -0.415923089 -0.275694698 -0.122014962
-0.0630914196 -0.0808416456 0.0316635743 0.105705291 -0.047783751 -0.0296941493 0.0916628838 -0.0192799345
-0.0983641148 -0.0578900911 0.00234083715 0.101862542 0.185042202 -0.0659320578 -0.193675414 0.0198970716
-0.133682415 0.328910261 0.166405842 0.32608965 0.0619145744 0.0751739368 -0.0953166261 -0.0711725354
-0.219756782 -0.150280952 -0.0946049765 0.145018756 -0.118760757 0.0922598839 -0.113415852 0.236399293
-0.0581175946 0.295227885 0.118530385 0.132543385 -0.0640778914 0.179488763 0.0637566 0.0676938444
-0.249375165 0.255563468 0.0510756969 0.311654091 -0.0186544936 0.160112306 -0.287686616 0.187561542
-0.248178974 0.376434654 0.0387356021 0.103461355 -0.22813046 -0.0254055113 -0.404143631 -0.270236343
-0.717313111 -0.665272772 -0.249088928 -0.395121247 -0.0501821041 -0.502732396 -0.208968252 -0.30791977
-0.124722168 0.0158071052 0.149347916 0.0104034068 0.0764303133 -0.0519652329 0.149793476 -0.142662406
-0.0511254109 0.022812672 0.0734915808 0.0575936958 0.273755133 -0.148452193 -0.131954744 -0.111966014
-0.0270246044 0.314141899 0.24531208 0.139612153 0.218551844 -0.0107768523 -0.134105459 -0.285943121
-0.22903724 -0.0668588132 0.0204966515 0.0239453241 0.0192302056 -0.0669556335 -0.0423246622 0.106072597
-0.0720907822 0.324665785 0.260111153 0.177339807 -0.056637302 0.0682891384 -0.0239563212 -0.0245269593
-0.102193095 0.238439828 0.200343639 0.239587575 0.0673414022 0.0769945756 -0.235092923 -0.00796792097
-0.239823863 0.405963987 0.0979447365 0.0904467553 -0.125561327 -0.0289540961 -0.339835048 -0.37183404
-0.618341863 -0.428605974 -0.237035662 -0.264120579 -0.220134705 -0.366900712 -0.237520084 -0.300999463
-0.346907288 0.196478993 0.156336322 0.0288376547 -0.171655491 0.117759503 0.0259173587 -0.332281053
-0.469691962 0.138671324 0.041841425 0.17978479 0.046748545 -0.0109910825 -0.22465843 -0.224308103
-0.395917714 0.583455443 0.172917947 0.184834287 -0.0345993452 0.0429486893 -0.19997558 -0.419911534
-0.71180737 0.166062474 0.06946861 0.102122769 -0.165473878 0.0783802792 -0.230154529 -0.0866311342
-0.37581715 0.463545084 0.140879512 0.0761500895 -0.276228964 0.184920743 -0.141626969 -0.292095184
-0.686045766 0.494287223 0.0896093547 0.216507137 -0.297477037 0.111137085 -0.428091347 -0.0940397233
-0.667895496 0.554982007 0.0213904511 0.0031060474 -0.438759267 -0.0781630352 -0.642677069 -0.750738025
-1.20598996 -1.17332709 -0.712621391 -0.242931738 0.315471977 -0.584931195 -0.181535929 -0.200354815
0.0884855464 -0.31601432 0.310801059 0.0664341599 0.357709467 -0.270293087 0.101926282 -0.0240370296
0.319108188 0.109274887 0.309899867 0.0426406339 0.43860665 -0.0273842141 -0.000604868459 0.116395339
0.0994830206 -1.04502082 -0.547480583 -0.541751683 -0.249560207 -0.364969075 -0.0211592931 -0.105608843
0.0975977033 -0.291930676 -0.0633502603 -0.115449741 -0.0367852375 0.0874429345 0.273290604 0.0828593299
0.278168738 -0.38950035 -0.107803211 -0.0500944741 0.18504402 -0.0864899531 0.00864366721 0.109454401
0.191613019 0.0399382375 0.109323859 0.183034286 0.173420981 0.175032243 0.235802308 0.148114458 0.137643635
-0.302068114 -0.21640265 -0.0779046118 -0.108034164 -0.0408702008 0.0782866329 0.324300259 0.208636552
0.0175707173 0.150362283 0.023594575 0.0242251512 0.297673613 0.247356534 0.150096297 0.0779413506
0.0798629373 0.028618522 0.067054294 0.0512376763 0.205715448 0.069104284 0.26936394 0.0676574409 0.175338253
0.0288033802 0.0894863456 -0.227956817 0.111922778 0.0190319568 -0.0312816761 -0.326856047 -0.643645346
-0.392241776 -0.367131203 -0.293345302 -0.27756846 -0.146407932 -0.210087284 -0.0944745019 -0.0489088818
0.0831197053 -0.133388877 -0.0602639392 0.132057026 0.231200337 -0.142827868 0.00465269666 -0.0856788456
0.0256637353 -0.0305751432 0.157858163 0.0417370573 -0.00331923808 -0.00499711791 -0.0410426855 0.318638116
0.214967772 0.181275576 0.0528083965 0.15884687 0.0376865305 -0.0972573906 -0.187226921 0.0238550808
-0.0196873713 0.0212545339 -0.204149112 0.0697026923 0.0796576068 0.235285252 -0.134327739 0.318832994
0.120464347 0.0499596857 -0.231447354 0.241218895 0.156308979 -0.0495318212 -0.203503653 0.325326115
0.147731483 0.181129694 -0.0344139896 0.227495447 0.0170690827 0.0749071166 -0.276438802 0.403793991
0.140383124 -0.00933147781 -0.225124672 0.119031049 -0.254424363 -0.270851016 -0.585587382 -0.386961401
-0.285410643 -0.25552246 -0.341646671 0.135471463 0.178114533 0.00306994095 -0.22157304 0.0573665574
-0.0149170607 -0.202927813 -0.359296888 0.583249032 0.166128933 0.216728464 -0.172812328 0.0729866326
-0.232936695 -0.32248643 -0.684174418 0.608328164 -0.197125867 -0.568859398 -1.13098097
    """,
    """
-0.445177823 -0.345368207 0.127250984 0.544838727 -0.347512543 -0.120738477 -0.124370508 0.0103820004
0.0351132751 0.353749841 0.321694016 0.431743592 -0.0873684362 0.0467410386 -0.0730754808 0.04829311
0.0107185589 0.266044348 -0.0101521593 0.0440613627 -0.0326605923 -0.125204638 -0.221715927 -0.580085039
-0.671395421 -0.150604203 -0.247659683 0.278039008 -0.394412518 0.0759868696 0.154714465 0.452730656
-0.227362797 -0.0177100357 0.0134181483 0.195337459 -0.010824332 0.100350372 0.131970942 0.274267823
-0.332023233 0.132637888 -0.0376303047 0.308409274 -0.193179011 0.196498096 -0.0321438164 0.294394135
-0.0129794963 0.217485681 0.00736135989 0.128185883 -0.12754719 0.124350555 -0.216699734 -0.126867592
-0.353511006 -0.0583959073 0.169345111 0.350365818 -0.13292101 -0.081272848 0.247329965 0.329718947
-0.0396456942 -0.0662332177 0.156876668 0.0410811082 -0.0904640183 -0.195169687 0.0707466006 -0.125033647
-0.216874912 0.0908560827 0.0803642869 0.269139171 -0.187972486 -0.0467588715 -0.0544476584 -0.0433145948
0.0253911205 -0.0402429514 0.00620648405 -0.19841285 -0.299851 -0.554249406 -0.471793145 -0.621784568
-0.702784181 -0.294099957 -0.198339537 0.134406775 -0.286553562 0.0148878284 0.221648768 0.417547345
-0.193689466 -0.0295157079 0.0438370369 0.0701431185 0.0181903094 -0.00595070841 0.152272642 0.168844789
-0.175439447 0.0320137627 0.0585639663 0.196348369 -0.0993305296 0.0708223879 0.0872372687 0.117301568
0.102443643 0.0419308022 0.0972336382 -0.0684148595 0.00998666976 -0.0921107158 -0.0547990762 -0.329600662
-0.304305881 -0.15363273 0.246168256 0.246719047 -0.193616956 -0.110400677 0.330070406 0.280107349
-0.00448628142 -0.12625818 0.200758681 0.000796533423 -0.122265868 -0.285459399 0.153765678 -0.146873772
0.000902207103 -0.0344796479 0.24257195 0.0974250212 -0.0993074104 -0.299370855 0.0564231537 -0.207620412
0.103136927 -0.172117412 0.109037749 -0.392680258 -0.177366152 -0.563396215 -0.238773867 -0.876613081
-0.445635051 -0.228578612 0.0411822014 0.233775511 -0.158598244 -0.00298153376 -0.000509701029 0.0549438223
0.0934889168 0.129511416 0.102334879 0.0813621953 0.195035979 0.167580962 0.0279165935 -0.1083076 0.0535188131
-0.0520501323 -0.167458758 -0.36330384 0.28454408 -0.00787492655 -0.558409095 -0.795011282 -0.647676885
-0.232976779 -0.188371435 0.220792428 -0.374640346 0.0029959511 0.193155512 0.520205081 -0.307140142
-0.00762947835 -0.0681216642 0.0967442989 -0.0428759009 0.18996352 0.23180899 0.411160678 -0.263182878
0.0408901311 -0.0176108405 0.319177985 -0.103487834 0.20226568 0.0596027523 0.271724373 0.00777751068
0.0981887802 -0.0439886115 0.0635747537 -0.0623550415 0.0314045139 -0.126995966 -0.0493204519 -0.276691467
-0.155573919 0.166459441 0.322791696 -0.164728403 -0.0899044722 0.365151316 0.317346305 -0.154131442
-0.163312882 0.121614002 0.00845787209 -0.00949419942 -0.108349293 0.1342161 -0.0296616443 0.0035528061
0.0919196755 0.152584031 0.203526944 -0.124102585 -0.211125672 -0.00827490538 -0.0963206887 -0.0935898796
-0.0862950906 -0.0601402074 -0.165566549 -0.261677653 -0.340598971 -0.240450799 -0.501902759 -0.506551445
-0.217963606 0.0221324414 0.346698642 -0.355070144 -0.0418583937 0.0841636658 0.350813329 -0.289649099
-0.0300700516 0.0489673056 0.202387378 -0.0728065521 0.0340973511 0.194009006 0.342665315 -0.115224056
0.0741372332 0.10220059 0.412795991 -0.272358656 0.0281860288 -0.118643492 0.136885777 -0.0254059061
0.151940703 -0.0116752293 0.083006449 -0.105166778 -0.0353788957 -0.19304058 -0.122395746 -0.225848213
-0.0730370656 0.424670279 0.36396119 -0.294216126 -0.19498834 0.277958184 0.165381044 -0.139912948
-0.108256161 0.188970163 0.0652090684 -0.117533483 -0.284645796 0.192840591 -0.0983654931 0.0784208551
0.119403712 0.309881121 0.29183495 -0.25320828 -0.381695777 -0.144128054 -0.190481603 -0.0974887013
-0.123333886 -0.0552712493 -0.26820609 -0.354171634 -0.549153626 -0.476817369 -0.716133416 -0.649712622
-0.22513628 -0.0875412449 0.13990657 -0.289905906 0.00322933821 0.238446936 0.436968982 -0.275486439
-0.0762468204 0.0378578566 0.0360293053 0.0420352705 0.168704346 0.264637053 0.240341678 -0.168212131
0.000587273797 0.0931365862 0.177725345 0.00925314613 0.0568735488 0.149070576 0.163409278 0.0226469394
-0.0239233375 -0.00575845083 -0.0424841084 -0.014819799 -0.00857042708 -0.0238274112 -0.250515968 -0.264610469
-0.258304715 0.231364876 0.273577631 -0.141978472 -0.173985064 0.364128441 0.245600134 -0.0542775318
-0.133525565 0.16710791 -0.0410170108 0.0739410818 -0.157251313 0.211484715 -0.15030998 0.0505320504
-0.140719667 0.357565701 0.0865020007 -0.0797582716 -0.309261262 0.0764698163 -0.237988606 -0.0205338821
-0.354154855 0.0146290436 -0.418447077 -0.232378826 -0.595100105 -0.273667395 -0.706833482 -0.444416106
-0.241059884 0.126993015 0.261621654 -0.39245379 -0.134300202 0.117747359 0.275112718 -0.241804555
-0.0495580398 0.123108007 0.113208011 -0.0635326877 0.0539314076 0.241271451 0.24751097 0.029056048
0.0450980142 0.262583822 0.237304166 -0.217955858 -0.159316465 0.0993591249 -0.0297867153 0.118445277
0.104962617 0.0833501145 -0.0633855611 -0.0441787317 -0.173473001 -0.0834908858 -0.312749267 -0.0992804095
-0.109761164 0.399380624 0.360499024 -0.241970643 -0.371740878 0.274599642 0.188519105 -0.051253885
-0.149827123 0.243224859 0.0117787998 -0.117024258 -0.297991782 0.226299912 -0.178664565 0.187803328
-0.0795092136 0.443242669 0.156719416 -0.194840163 -0.50644356 0.0308955703 -0.268731177 0.0987403318
-0.276982129 0.0987650156 -0.383033186 -0.1812457 -0.563456714 -0.205130801 -0.808112144 -0.590732515
-0.110466644 -0.325545281 0.177699521 -0.171228901 0.109011114 0.110792898 0.379126161 -0.211024061
-0.0798759013 -0.167287409 0.0326630659 0.0732957348 0.247265905 0.162608936 0.21571663 -0.196372211
0.127856135 -0.0265881736 0.315190226 -0.0594432652 0.216927394 -0.0699626058 0.222211212 -0.0358220525
0.110722408 -0.12555179 0.00739647355 -0.000977193122 0.172280863 -0.182124168 -0.103578582 -0.0998797119
0.0454475582 0.0448529311 0.213481396 0.0109583614 0.0357321091 0.154001191 0.16086562 0.0706508309
-0.054709021 -0.0370839462 -0.206270009 0.117137417 0.0592675209 -0.00974113308 -0.204628408 0.0391442738
0.0601750165 0.00406101905 0.0709897727 -0.127145365 -0.0796744078 -0.17718339 -0.197604343 0.0245564524
-0.0397449024 -0.289530456 -0.387316048 -0.172374174 -0.309840441 -0.51158911 -0.763395786 -0.358622342
-0.100287057 -0.058942046 0.242880121 -0.307922274 0.00430760207 -0.0359594673 0.246275082 -0.189441964
0.0154126752 -0.0914987549 0.121544145 0.0663289204 0.148114502 0.0934600681 0.159946412 -0.0495833419
0.171239793 0.0976849422 0.32882911 -0.199214146 0.109050736 -0.12141642 0.11628931 0.0329594836 0.233347848
-0.138567731 0.0745423064 -0.0763156638 0.0159192421 -0.200472325 -0.212219864 0.0304515604 0.0946730301
0.183719426 0.238450021 -0.143080071 -0.0688912272 0.0463003591 0.0413719192 0.058503475 0.104766905
-0.00451389886 -0.0834841505 0.00665637339 -0.103410885 -0.0586928539 -0.364053249 0.148482084 0.225168288
0.075647071 0.136629447 -0.228967935 -0.183419198 -0.302990824 -0.35740912 0.128362954 -0.0120806908
-0.22689794 -0.186731339 -0.220921367 -0.40286988 -0.572721362 -0.745977163 -0.519797981 -0.278304428
-0.149754629 0.0837110654 -0.12723653 0.0500155464 0.197194666 0.249801204 -0.203666642 -0.0332766175
-0.0773039535 -0.0669490844 0.138755813 0.178098008 0.207590878 0.163917035 -0.0992062315 0.0336631984
0.0854407102 0.0946481451 0.0058330996 0.0702103451 0.0480227992 0.1010333 0.0761902705 0.0833000243
-0.0636027455 -0.154163316 0.110032506 -0.0408316664 -0.138324797 -0.281101942 -0.0506556667 -0.0137858372
0.158499435 0.0974754915 0.0268422496 -0.0372462757 0.222820699 0.0769557655 0.0695336908 -0.0719935745
0.0210791063 -0.227794439 0.138912782 -0.020755237 0.0721139535 -0.258108556 0.230572522 -0.0120338602
0.163616776 -0.0711645037 0.036889717 -0.156923622 -0.0639459193 -0.384206414 0.174209982 -0.15295136
-0.135995507 -0.501964629 -0.0606225058 -0.381508917 -0.442378819 -0.91919893 -0.357147217 -0.178004757
0.0677467808 0.272139043 -0.228785202 -0.121098638 0.100361392 0.218827128 -0.163716391 -0.0103940805
0.0319553837 0.0423059091 0.0914739743 0.119155481 0.181436822 0.0836999044 0.0381433628 0.139427632
0.248973474 0.217755407 -0.0794223621 -0.0868256912 -0.0126188938 -0.0412379131 0.162166312 0.123778239
0.112227321 -0.0974637717 0.0589616857 -0.0773373842 -0.149015188 -0.354848683 0.0534068719 0.0207930878
0.261323571 0.247186601 -0.0951920897 -0.160874307 0.194941595 0.0737144276 0.203365073 0.0083083231
0.0523831658 -0.105099179 0.128592968 -0.160327181 -0.0370666385 -0.332554549 0.371045053 0.169818699
0.300426841 0.0569703169 -0.0134579791 -0.339382261 -0.144457847 -0.551835954 0.252245545 -0.052913595
-0.0048978827 -0.499890119 -0.0865333751 -0.510879695 -0.505404234 -0.900297403 -0.452734292 -0.248543769
-0.186773881 0.10221076 -0.103721976 0.0729132518 0.223340288 0.36085251 -0.228498101 -0.0952883661
-0.0501136929 -0.0200371575 0.0718668625 0.21734339 0.22320886 0.217453435 -0.236193016 0.00574519765
0.022236418 0.219646707 -0.0580694713 0.153740942 0.0992004573 0.284849763 -0.0636576638 0.0546239689
-0.0702971742 -0.029480584 -0.0607580543 0.0511888526 -0.0732594579 -0.142859548 -0.113411434 -0.181312308
0.228222087 0.178695396 -0.0662949905 -0.108203575 0.292451769 0.237333328 -0.0238494258 -0.1653101
0.0958774686 -0.139359012 0.120814525 -0.15226087 0.150016218 -0.132063583 -0.0179847963 -0.0845035091
0.222106382 0.0992850512 -0.093511112 -0.249268889 0.0817488879 -0.201122522 -0.105157204 -0.189896539
-0.0673404858 -0.230390921 -0.243746221 -0.455183089 -0.276737213 -0.662666261 -0.370380729 -0.18249163
0.015871644 0.244169071 -0.265392035 -0.144596577 0.081473209 0.261003226 -0.198694751 -0.0200603306
0.0308449436 -0.0053885933 0.130327478 0.156143412 0.230000868 0.147897691 -0.107637323 0.0955790356
0.147039592 0.325969309 -0.280054539 -0.0675484911 -0.0267137643 0.111835472 0.0298479237 0.0722595379
0.00458538486 0.0821053386 -0.0745969787 -0.0971408859 -0.114036404 -0.214244157 -0.0787052363 0.0476715043
0.349020839 0.27973792 -0.0987189114 -0.295898199 0.245379716 0.154416189 0.018838048 -0.16551502 0.102119975
-0.0439374894 -0.0628723726 -0.247977525 0.163535625 -0.153176799 0.1186627 0.0564840809 0.332356453
0.21288316 -0.210957974 -0.409946978 -0.0555927753 -0.236860156 -0.071359545 -0.151070103 -0.109379143
-0.295246303 -0.379186869 -0.701066792 -0.438527644 -0.726261318 -0.458161771 -0.317307085 -0.014869649
-0.0591287017 -0.037333589 0.0186555851 0.321962357 0.293515563 -0.117651507 -0.175852507 0.0114653483
-0.0632259175 0.199182183 0.16871877 0.344161719 0.190199614 -0.189157441 0.00719154486 0.100832686
0.176292658 0.0596048646 0.150909841 0.179908469 0.192666247 -0.00667199958 0.0225290544 -0.00505384849
-0.141354322 -0.000718832074 -0.0112171285 -0.0469873883 -0.260731548 0.0176522024 -0.250291109 0.299345613
0.0271079913 0.0719052851 -0.252010465 0.357022583 0.0732481182 0.11473991 -0.26192981 0.10045132 -0.257799864
0.152414113 -0.235859662 0.327328205 -0.254057854 0.0559327677 -0.110591881 0.201639086 -0.00556146912
-0.0307518374 -0.356459856 0.103801034 -0.248063311 -0.0544099733 -0.303529173 -0.108108401 -0.561542094
-0.175019294 -0.503010869 -0.344770312 -0.677600563 -0.252696753 -0.144132853 0.0943088755 0.079428643
-0.0424632281 -0.184798837 0.266678274 0.148658663 -0.015881978 -0.132300258 0.105265312 -0.0308162812
0.228334308 0.0282495134 0.272551745 0.0185487252 0.000864131551 0.103003174 0.257689208 0.247547492
-0.0950607583 -0.0764201432 0.0469238311 0.0254608653 0.0847187489 0.024793338 0.123003289 -0.0679645613
0.00437253434 -0.103665784 -0.00112359144 -0.28718102 0.124330118 -0.220433637 0.427075714 0.129790604
0.0488860756 -0.372797042 0.342142254 0.136730522 0.0758721232 -0.261254877 0.249247953 -0.184854299
0.194022745 -0.337541848 0.139860317 -0.24761498 0.199323058 -0.0628193468 0.366770953 0.195526004
-0.166038245 -0.483350813 0.116683558 -0.366964698 0.0633561313 -0.225444347 0.111232735 -0.392953604
-0.15573141 -0.593939543 -0.39244628 -0.793109298 -0.411503613 -0.167377844 -0.18664676 0.0555186346
-0.119996324 0.138748214 0.153808758 0.340849429 -0.118965715 -0.0273733549 -0.169133499 -0.11469499
0.193672851 0.235159978 0.178395808 0.122557372 -0.113540187 0.0982115194 0.00474586617 0.193047434
0.0417007357 0.255288452 0.0541027896 0.193796739 0.0244313218 0.0838640258 -0.0684572309 -0.132281363
0.0767770261 0.0521127023 -0.128980681 -0.254384249 -0.0730605349 -0.0592732877 0.0830263495 0.0308641233
0.122407369 0.000953738461 0.158967257 0.117150992 0.124858707 -0.0456610359 -0.108493231 -0.327378035
0.247567862 -0.0159938242 0.00318594649 -0.30175516 0.134990707 0.0420009829 0.0896909609 -0.0479559079
0.00129968498 -0.147736117 -0.110747457 -0.302513272 0.0762136355 -0.153086811 -0.30664894 -0.553599894
-0.130294889 -0.402595431 -0.52409786 -0.738847494 -0.316520303 -0.113241836 -0.0268045496 0.171687201
-0.128445938 -0.0140425609 -0.00552610168 0.192277804 -0.037591897 0.0554588251 -0.0549500547 -0.0227005985
0.189499125 0.175425857 0.117503487 0.187577352 0.0320591033 0.145613849 0.174631432 0.300738454 -0.0753813237
0.0151982345 -0.0864166915 0.0750626326 0.0988297239 0.192507118 -0.00111468404 -0.00256320788 -0.0172765516
0.0485278219 -0.195046395 -0.291097313 0.142100722 0.0769914687 0.215477854 0.181086689 -0.00754800253
-0.0801806673 0.0993962884 -0.0422355942 0.180079281 0.013325463 0.0330303907 -0.190567464 0.197176844
-0.14344725 -0.0623119101 -0.387894422 0.253148258 0.10298264 0.231442124 0.0270631965 -0.124087222
-0.324434191 -0.209142908 -0.451073289 0.157110527 -0.125278488 -0.114846945 -0.409816682 -0.105833478
-0.42385608 -0.555074394 -0.916500926 -0.258714557 -0.289435357 -0.0334743038 -0.074316971 -0.0090540899
-0.00222954922 0.231804729 0.259273976 -0.0199542902 -0.135611221 0.0486063063 -0.25434342 0.336930096
0.173152193 0.291946471 0.0545713492 -0.0801304728 0.015856171 0.0920055211 0.159711897 0.0488195457
0.0497732274 0.109264269 0.21561949 0.0271349475 0.0114371479 -0.0956694782 -0.212267816 0.0930178612
0.0409610979 -0.116149858 -0.221286669 0.135552049 -0.157307759 0.225571349 -0.0806016177 0.262767375
-0.0411544815 0.213901609 0.0174400806 0.263944685 -0.123619378 0.0338386782 -0.431123614 0.309559166
-0.0303388257 0.109717116 -0.386284888 0.185135469 -0.0389549807 0.0753471702 -0.137043595 0.09130615
-0.168707848 0.0191970952 -0.36754173 0.220964953 -0.176993385 -0.169111535 -0.564583659 0.0338581912
-0.347386599 -0.442702919 -0.965729415 -0.14184083 -0.224867895 0.17566888 0.0743776262 -0.0302481223
-0.0732878149 0.121340461 0.0537158251 0.171384156 -0.0842799172 0.118501268 -0.121085607 0.302816749
0.179804906 0.165748313 0.0241357572 0.0320156515 0.102527343 0.221977681 0.219107956 0.0827202126
0.00875272043 0.0681787729 0.0570840836 0.172562748 0.0818310231 0.0560679622 -0.145323992 0.110599652
-0.0284722671 -0.134551153 -0.363472402 0.224109218 0.0363464095 0.360337049 0.0531865247 0.147632346
-0.159898058 0.243045032 -0.149946466 0.416412324 -0.0387051813 0.0742154717 -0.318894684 0.325207919
-0.167747542 0.0640331432 -0.414007217 0.294258595 0.127591759 0.333559304 0.0490737483 -0.0627798364
-0.28058368 -0.107029326 -0.554453135 0.271972567 -0.0640801638 -0.0094788922 -0.567237496 -0.0512404293
-0.467458099 -0.490192473 -0.968652546 -0.392839313 -0.137780413 0.178453341 0.263127208 -0.114362098
0.00351878209 -0.100757025 -0.00360425329 0.149726361 0.207825646 0.134626746 0.171650559 0.0323692448
0.163535655 -0.105692796 -0.108985253 -0.0765739903 0.00609983271 -0.207748666 -0.18893224 0.0317753032
-0.228013158 -0.494720995 -0.631851077 -0.230052114 -0.00161181064 0.0603852049 0.157917634 -0.18313399
-0.00930722617 0.0426243842 0.270596892 -0.013355745 0.0711951032 0.0349557586 0.0592155531 0.148161307
0.110145018 0.0317791067 0.148985237 0.00334901782 0.235725701 0.128995657 0.325891882 -0.199403912
0.0295126587 -0.144556001 0.029371433 0.0911538526 0.161108732 -0.047260128 0.0308237989 -0.0738566592
-0.0303997044 -0.320465267 -0.189157501 0.0314969569 0.00509684626 0.250787675 0.208036348 0.0313483849
-0.141394958 0.188333154 0.02680883 0.0920077711 -0.03761838 0.0321583636 -0.141727343 0.0375966877
-0.193602413 0.0362900831 -0.348039389 0.214771912 0.0813833401 0.200894326 0.0886059105 -0.152738854
-0.37143153 -0.161251605 -0.32128492 0.00373707456 -0.150996402 -0.169835031 -0.368357211 -0.267607868
-0.574049294 -0.503986061 -0.664800406 -0.131323084 -0.0468162932 0.177876726 0.162926391 -0.0772437751
-0.13925685 0.199361637 0.146146581 0.0790092722 -0.101286277 0.146292776 0.0501527674 0.232790753 0.113024674
0.169284999 -0.040499799 0.139454499 0.211357027 0.224992126 0.269002169 -0.0888783634 -0.0321958847
0.0853944346 -0.0417875685 0.13158749 0.108972438 0.0649335682 -0.00605331408 0.0318152159 -0.0349501558
-0.135691673 -0.413604587 0.135910839 -0.0236195438 0.378385544 0.148091197 0.120386973 -0.265324295
0.26077193 -0.0919531435 0.254842252 -0.101607956 0.219036207 -0.193176955 0.258573711 -0.272371709
0.0724621043 -0.354586244 0.297674835 -0.0224740542 0.296954006 0.115507834 -0.140381202 -0.384994358
-0.00794968102 -0.388033152 0.107769243 -0.23526758 -0.0572519787 -0.425573111 -0.140035987 -0.6765064
-0.382208169 -0.888528585 0.236038566 -0.129025996 0.0733537972 0.0925961509 0.313622355 0.145354107
0.0436643511 -0.117874913 0.359755218 0.0950990841 0.10766425 -0.126578808 0.277671367 0.278629959
-0.0148408003 -0.0222143885 0.0383594297 -0.0144961253 -0.305309236 -0.43895486 0.317666203 -0.175501898
-0.4758026 -0.825249791
    """,
    """
-0.0449466594 0.407847792 0.8906672 1.37542975 -0.468377292 -0.113254003 0.248540714 0.458193779 -0.0309664328
0.284474164 0.59547919 0.844542563 -0.80150336 -0.62728554 -0.370888531 -0.20298703 -0.316178292 -0.0756511092
0.0671696514 0.0973806232 -1.30448616 -1.02342749 -0.789592624 -0.569684267 0.0996161625 0.0658186227
0.694791079 0.630064011 0.710813105 0.653530717 1.2338407 0.95292598 -0.156472042 -0.587667286 0.686786056
-0.0335953943 0.319465041 -0.15400371 1.06784427 0.615459323 -0.177863732 -0.364162982 0.205377907
0.0364206657 0.497850388 0.122746684 0.761689961 0.508718848 -0.398276865 -1.15674841 0.0622890331
-0.757249355 0.202116832 -0.596148551 0.610616088 -0.301476687 -0.150597423 -0.0662561953 0.345147818
0.276898026 0.187147319 0.166068062 0.643650651 0.544782877 -0.400822043 -0.929462731 0.109697431 -0.37138325
-0.160899535 -0.60577035 0.373168319 -0.203292713 -0.507502019 -0.549416721 -0.22594361 -0.362099558
-0.0808033869 -0.28123641 0.0723355934 -0.141488865 -0.870474696 -1.57655907 -0.495339662 -1.23834932
-0.507705212 -1.2668575 -0.186084613 -0.982942998 0.398798227 0.382072151 0.37412262 0.255252659 1.02113688
0.869463205 0.88278687 0.723652184 0.178228155 -0.353678882 0.323897123 -0.277332395 0.789440989 0.197290063
0.752233565 0.177237794 0.0725727826 0.0289051104 -0.200962961 -0.450222403 0.889476717 0.635562718
0.403656512 0.230197668 -0.0522608869 -0.787615418 -0.38868174 -1.25106978 0.573915064 -0.102377623
0.134146497 -0.658696115 0.0842166245 0.224435732 -0.0481426641 -0.0391104929 0.560385525 0.509945989
0.402622759 0.199529439 -0.10577929 -0.59391892 -0.185717002 -0.781281114 0.254139692 -0.28831315 0.116698831
-0.529694676 -0.164363265 -0.154809877 -0.766071081 -0.845719934 0.32649982 0.217494428 -0.400778353
-0.546574652 -0.535704732 -1.10587323 -1.05030942 -1.72470605 -0.0180047173 -0.686321378 -0.743659973
-1.47813344 0.600509822 0.658298135 0.607367873 0.325875223 0.486350685 -0.027678743 0.612605691 -0.0846136883
0.397238046 -0.0663409606 0.382861912 -0.257710278 0.158542797 -0.369224429 -0.135895327 -0.793349802
0.265400022 -0.425785929 -0.242457792 -0.943052232 -0.0677585229 -0.643752277 -1.18232918 -2.06350374
-0.00534583163 0.378958702 0.495026767 0.967233956 0.443539917 0.795274138 0.95128113 1.2767117 -0.449713349
-0.0861045495 0.312524736 0.538080633 -0.0947027355 0.203449592 0.531555891 0.817824185 -0.417319149
-0.0438336618 -0.0998144746 0.295705855 0.186604008 0.521311104 0.519063413 0.754261136 -0.781954706
-0.52475965 -0.306704581 -0.112886801 -0.373687625 -0.237985194 0.0243730117 0.0213377401 -0.400972784
0.201811403 0.123456739 0.636450052 -0.0525335595 0.430483639 0.357191414 0.700210571 -0.874824166
-0.334566265 -0.240709737 0.13938573 -0.699148893 -0.244201601 -0.0997163728 0.114884436 -0.784557343
-0.335830003 -0.486140966 -0.0680600405 -0.342479855 -0.0733115077 -0.179562837 0.0689546019 -1.30282152
-0.980174184 -0.966715872 -0.672991991 -1.09002221 -0.840982497 -0.818555832 -0.585593522 0.152095288
0.0959812999 0.843829513 0.561561644 0.713433385 0.456588835 1.26111448 0.980661452 -0.0597257689 -0.560350657
0.783844709 0.16932261 0.240350097 -0.351346642 1.06241679 0.361799806 -0.101612292 -0.395663023 0.388750494
0.028639935 0.468650281 0.0257042125 0.840207696 0.494148821 -0.337229043 -1.11745107 0.23917827 -0.631973743
0.0910115391 -0.804412067 0.589757442 -0.352835625 -0.107936531 -0.115412802 0.481638223 0.305424333
0.213297278 0.0669195354 0.684871674 0.437779456 -0.412873149 -0.888606012 0.243947774 -0.277391821
-0.183680654 -0.710778952 0.368876874 -0.265804559 -0.41600734 -0.657812119 -0.0878489241 -0.426118463
-0.0753544271 -0.401495725 0.187057748 -0.233389169 -0.850960374 -1.56815624 -0.342261195 -1.1475662
-0.548323989 -1.3324008 -0.143647432 -0.972166419 0.178021207 0.62346673 0.186906785 0.650392056 0.732712567
1.15038955 0.754526258 0.807188451 -0.15247272 0.246358931 -0.0323977135 0.203667402 0.190765426 0.540654898
0.29563719 0.545925915 -0.0494965538 0.316121042 -0.553443611 -0.0866015851 0.660052478 0.889628351
0.033993911 0.392254829 -0.386826724 -0.0955190361 -0.819534838 -0.49267751 0.0694691762 0.299445122
-0.445667058 -0.302678287 -0.18776083 0.41636011 -0.265981764 0.211635694 0.265170306 0.727697909 0.0908744857
0.451167643 -0.509269416 -0.0500671938 -0.593179226 -0.146167085 -0.277576417 0.0686787069 -0.407585919
-0.145342365 -0.399195015 0.209042147 -1.05131114 -0.583185732 0.0490710251 0.560720503 -0.658249557
-0.319886446 -0.861391842 -0.495803624 -1.45488882 -1.14201558 -0.54523617 -0.237348229 -1.29907119
-0.951741278 0.468324482 0.282480687 0.512016833 0.244016409 1.05185032 0.703500748 1.01936471 0.616466999
0.377848446 -0.326030403 0.452276826 -0.291802049 0.666762531 0.0370626897 0.749247789 -0.00416369736
0.241735414 0.0553165376 -0.168653995 -0.403365761 0.955000341 0.479428947 0.473158002 0.132308632
-0.0368112363 -0.692985594 -0.249066964 -1.08582616 0.599517286 -0.171816275 0.185311735 -0.765710711
0.217537194 0.123957984 0.104197621 -0.067987591 0.531896174 0.358747631 0.397566408 0.119893685 -0.0893733203
-0.547719359 -0.10604357 -0.723544896 0.225911662 -0.351696134 0.147756144 -0.651279151 -0.0139470911
-0.287095577 -0.670150459 -0.915159523 0.384174973 0.101154402 -0.350067556 -0.718212545 -0.429560065
-1.12138426 -0.99872458 -1.67174292 -0.0467897728 -0.814768195 -0.651621103 -1.48176551 0.169261098
0.782611012 0.831049621 1.32336736 0.0667159408 0.520807445 0.550886154 0.877476037 -0.223970592 0.315184832
0.514478326 0.899831057 -0.451393932 -0.0694971532 0.113963492 0.486587316 -0.0928992555 0.292404294
0.32673496 0.694633186 -0.159208074 0.148099691 0.192838699 0.447268724 -0.450808197 -0.137041941 -0.025107963
0.261503875 -0.73442167 -0.42046541 -0.28503862 -0.169400886 0.0408020094 0.737539887 0.679990768 1.19356966
-0.764777005 -0.278643996 -0.170855612 0.336328566 -0.324137121 0.271259546 0.428355873 0.854461312
-1.49206889 -0.948815048 -0.76079607 -0.332075417 -0.304764837 0.257085383 0.140008062 0.558003843 -1.06393218
-0.710326672 -0.704750836 -0.361112118 -0.736258149 -0.3223598 -0.247162625 0.00212851609 -1.88564277
-1.49435127 -1.36721754 -1.1099776 0.469040662 0.297570318 1.22167063 0.988832831 0.359452575 0.0979096442
0.882404566 0.517531276 0.248725444 -0.244376078 1.0112555 0.475292981 0.0435191244 -0.508098483 0.689541161
0.0831545368 0.247176617 -0.0867661089 0.712376237 0.342848748 0.207653373 -0.194083676 0.489124507
0.109837145 -0.0854983777 -0.736973703 0.48926881 -0.319973052 -0.309511632 -0.953490973 0.206079826
-0.697595894 0.330718338 0.383329719 1.11980772 0.907220662 -0.473374188 -0.660138428 0.180299431
-0.0522251129 0.152151123 -0.182880953 0.876067281 0.319064349 -0.95096153 -1.49810755 -0.269383818
-0.85426271 0.131760523 -0.143954843 0.518730998 0.256316394 -0.669961572 -1.13221693 -0.310625434
-0.764682174 -0.315036297 -0.936865568 0.263558567 -0.481555581 -1.23033583 -2.14884353 -0.77686727 -1.7338779
0.497054577 1.00331283 0.546473503 0.901280463 0.321162492 0.8235026 0.260485023 0.579796374 0.175132826
0.617772579 0.263025075 0.556816816 -0.119556442 0.316791862 -0.115881458 0.15918313 0.321685642 0.779942811
-0.212779284 0.292524248 0.262092203 0.665923715 -0.428614259 0.0715855435 -0.0959513411 0.302639097
-0.517741859 -0.144630179 -0.232656658 0.0958653167 -0.822775722 -0.588998079 0.331731379 0.976804316
0.356808752 0.846913278 -0.471283406 0.0753639638 -0.488370895 -0.0428382121 -0.00828055758 0.595261812
0.0999757648 0.439385712 -1.01168358 -0.628217876 -1.04973483 -0.721131682 0.166839764 0.69528991 -0.460727006
0.0195633527 -0.605162919 -0.107909724 -1.23961663 -0.916901112 -0.247840494 0.120234191 -0.895304501
-0.514608562 -1.33214664 -0.913211882 -1.93017471 -1.62201583 0.748865306 0.619965971 0.811435819 0.580624044
0.613046288 0.411964893 0.595463514 0.25816077 0.569867909 -0.00540462462 0.717894077 0.0734535009 0.33746469
-0.251592278 0.365277976 -0.281081259 0.586752713 0.395415723 0.197417557 -0.0681680664 0.595210731
0.285924554 -0.00393862557 -0.396627009 0.287365049 -0.288825154 -0.0479992554 -0.718333781 0.239777923
-0.52375567 -0.338869482 -1.05454862 0.655617952 0.637672246 0.742096603 0.478287041 -0.075248085 -0.377467573
-0.18152073 -0.520518005 0.47926119 -0.00796074141 0.5310148 -0.172754779 -0.540869355 -1.15932524 -0.63597405
-1.1839782 0.479749829 0.231491208 -0.0356822535 -0.379712701 -0.210038036 -0.601857305 -0.833494604
-1.2534579 0.141969398 -0.660932183 -0.340232313 -1.0007478 -0.822797477 -1.49828732 -1.29208982 -2.05399132
0.00488030631 0.347688198 0.51638329 0.79315269 0.493534952 0.82176286 0.910553992 1.18445051 -0.361813337
-0.0965811461 0.312328637 0.486631304 -0.00448048953 0.200804546 0.492977768 0.715673387 -0.410623372
-0.112095825 0.0578017421 0.246831 0.250147223 0.459445626 0.589810967 0.658290088 -0.783269167 -0.599800289
-0.259079367 -0.173599169 -0.329016209 -0.271972179 0.0599024519 0.0659173876 -0.362096339 0.197949231
0.061894726 0.421125919 -0.00766221015 0.406762421 0.314430773 0.713555992 -0.748521745 -0.389142781
-0.281836212 0.0701810941 -0.547301471 -0.260776103 -0.122754447 0.154399261 -0.788573682 -0.379544169
-0.458248466 -0.131552324 -0.335848778 -0.0878852084 -0.134927183 0.141948014 -1.2109251 -1.04891586
-0.923649967 -0.731945634 -0.999547482 -0.789165497 -0.664460421 -0.631909251 0.231842861 -0.0557561703
0.859366536 0.457297564 0.766508579 0.395086616 1.34308803 0.853107333 0.0493824109 -0.712540209 0.850245833
-0.170984313 0.59417522 -0.350979686 1.15281713 0.185343042 -0.0780245662 -0.497346491 0.479304463
0.0189397801 0.585436523 -0.0202840492 0.960913002 0.351401508 -0.16667062 -1.38438296 0.410765499
-0.790460706 0.359369278 -0.946888506 0.812855005 -0.507985771 0.00105500303 -0.230683699 0.486881137
0.118781507 0.30574882 0.00233922456 0.764311969 0.290542454 -0.196751684 -1.07241035 0.326841563 -0.603011847
0.00784905069 -0.858195066 0.538048804 -0.37901479 -0.342864692 -0.755170286 -0.000432726054 -0.43431741
0.0186609831 -0.461608827 0.350724995 -0.328537345 -0.604869008 -1.76119816 -0.236171752 -1.43404067
-0.287979752 -1.45811772 -0.0488503315 -1.15142107 0.207506314 0.675258577 0.133534819 0.510366142 0.786411464
1.20440602 0.581613958 0.806691766 -0.132461026 0.231163308 -0.0945798606 0.12230134 0.329548955 0.642483711
0.257339925 0.356484324 0.0523614213 0.336437732 -0.469444335 -0.233432069 0.731069326 0.918535769
0.0749829635 0.280934542 -0.32801646 -0.144532293 -0.758547068 -0.629288256 0.141699955 0.382403016
-0.374295801 -0.300223947 -0.0569722131 0.449188828 -0.333085477 0.0613975003 0.34110409 0.788803279
0.0206555892 0.428038239 -0.425552875 -0.0212095622 -0.593717933 -0.278822601 -0.140414625 0.20313178
-0.430606216 -0.23394753 -0.235037968 0.0805310234 -1.00845718 -0.70126754 0.212343976 0.506159961
-0.564101517 -0.449498057 -0.855396032 -0.482792169 -1.45685768 -1.22067225 -0.392847598 -0.307725757
-1.19486809 -1.00963652 0.585969687 0.337437719 0.504276216 0.0704341754 1.1516757 0.725291848 1.0718528
0.446606576 0.517862439 -0.375559866 0.512004673 -0.562053263 0.950073302 0.056688834 0.80526036 -0.25192678
0.415659845 -0.0425454043 -0.0671889782 -0.530284286 1.02884281 0.506785035 0.525571167 -0.0270659849
0.237466618 -0.888598621 -0.117683992 -1.40835357 0.833595753 -0.397450536 0.30818665 -1.05581725 0.342104822
0.0955208316 0.0269811377 -0.311536819 0.729119718 0.466510087 0.369749546 -0.0677337125 0.213710308
-0.731967509 -0.0858979672 -1.05608475 0.456317753 -0.40206179 0.209763497 -0.883497059 0.0220869686
-0.293356121 -0.6495983 -1.08148789 0.575209558 0.0649944171 -0.229718596 -0.836095452 -0.0736158416
-1.2816298 -0.915594459 -2.06779766 0.135635957 -0.897494316 -0.538426459 -1.71457803 0.24775438 0.690745175
0.757915437 1.15295732 0.133607507 0.523930728 0.540875614 0.842674375 -0.111577138 0.279584646 0.488925874
0.793618977 -0.329258353 0.0276491363 0.155547425 0.462549388 -0.0780648291 0.269708991 0.364196301 0.58380723
-0.153775558 0.162843868 0.217484891 0.428911865 -0.472424358 -0.197516158 -0.00162030174 0.208760694
-0.637287438 -0.402517408 -0.248251975 -0.176089495 0.138559461 0.648320854 0.617619991 1.09720302
-0.627936184 -0.229561597 -0.170481011 0.196036428 -0.237388998 0.311195105 0.431671679 0.763567209
-1.29403198 -0.90069598 -0.729584336 -0.54205215 -0.188619137 0.180054754 0.149641126 0.463740528 -0.951607287
-0.650947928 -0.650329888 -0.458970666 -0.678083718 -0.32816565 -0.177800596 0.00964481756 -1.68527901
-1.48787081 -1.34515858 -1.31197476 0.585205197 0.280010015 1.13696742 0.812399387 0.498630106 0.0764886811
0.975812316 0.511166334 0.421995372 -0.45902133 1.10399544 0.173526078 0.251602262 -0.608006716 0.815740347
-0.149643913 0.311853468 -0.183377936 0.782505035 0.26059711 0.29293263 -0.337888807 0.668918073 0.0709845126
0.0704388022 -1.03522062 0.626537204 -0.482232153 0.0244697928 -1.14000511 0.368620664 -0.836621046
0.602959037 0.363884866 1.15593028 0.665057361 -0.329406053 -0.672361732 0.244495094 -0.316655219 0.339332789
-0.429866493 0.990055203 0.127187088 -0.676194608 -1.53933668 -0.0834694952 -1.22092247 0.257469416
-0.190471247 0.617490053 0.124390908 -0.575348616 -1.27537107 -0.173319235 -0.856888592 0.0112464828
-1.19872189 0.387047648 -0.68909514 -1.22104192 -2.21294093 -0.647415519 -1.76507282 0.527123988 1.02405751
0.439811587 0.764264584 0.504422545 0.826948225 0.191086903 0.473225534 0.241373062 0.650182545 0.174384058
0.446157485 -0.0154416868 0.326520443 -0.161631852 0.0378178507 0.340862453 0.75268966 -0.14426522 0.164903075
0.377569795 0.604808211 -0.358325958 -0.0697579905 0.0349289589 0.298607647 -0.467019022 -0.256173074
-0.19920136 0.0369950756 -0.840641081 -0.640617371 0.446780592 1.06362259 0.22644946 0.727899909 -0.267033428
0.186462089 -0.559758604 -0.17997475 0.0669803247 0.638271213 -0.0462451912 0.335951596 -0.897697449
-0.494330257 -1.09208083 -0.867836535 0.0661134049 0.676720262 -0.392437905 -0.0231040344 -0.423221529
-0.120181955 -1.15155733 -0.966414154 -0.285050571 0.0820536986 -0.918908596 -0.544233799 -1.16856992
-0.768378258 -1.86577952 -1.57959497 0.933828592 0.58915627 0.768256724 0.363776356 0.812764883 0.453696221
0.590107203 0.0566854291 0.734996676 -0.0803559124 0.747743189 -0.233870938 0.651892424 -0.238716602
0.46461606 -0.707398057 0.667958736 0.357646197 0.248306975 -0.200372547 0.723756969 0.204831243 0.111073606
-0.48787272 0.508561373 -0.509419918 0.107273534 -1.03238618 0.449906707 -0.579195142 -0.188174039 -1.36720145
0.834810078 0.612763643 0.687134206 0.301955909 0.108596675 -0.304606915 -0.196982965 -0.722291112 0.611016095
-0.073499307 0.623454869 -0.551874757 -0.298602968 -1.12377632 -0.551383257 -1.42600799 0.623773098
0.178845674 0.0388128646 -0.565651596 -0.0685436204 -0.695366263 -0.803254902 -1.25445414 0.345457077
-0.66809243 -0.247450352 -1.50988591 -0.725410104 -1.52227139 -1.17546916 -2.25006795 0.0269393083 0.421577096
0.810514331 1.06939924 -0.323487759 0.0473711938 0.215691403 0.478882134 -0.0624275841 0.23957701 0.488110632
0.642802477 -0.767723799 -0.489771008 -0.247982785 -0.126464009 -0.343623459 -0.168310255 0.0550949797
0.0395442657 -1.1586026 -0.958942652 -0.768562138 -0.700286865 0.27420783 0.0433084033 0.872889161 0.502605259
0.745824337 0.38613981 1.17591071 0.732677221 0.179962233 -0.632309139 0.847538173 -0.135748804 0.508085132
-0.31357047 1.0682205 0.184455857 0.0456100963 -0.40986079 0.462621242 -0.0359865502 0.577756345 -0.0608242713
0.869767606 0.237563372 -0.0914409757 -1.22949803 0.382638365 -0.862221956 0.262490064 -0.88286531 0.750003338
-0.615695477 0.0325027891 -0.117773883 0.374931335 0.0713495016 0.366751105 0.104612187 0.672473371
0.286711425 -0.17358543 -0.936258614 0.217075169 -0.641116083 0.139047012 -0.692502022 0.451720834
-0.440610319 -0.349983275 -0.744169891 -0.0695409402 -0.475209624 0.13303788 -0.374105006 0.282986999
-0.269338191 -0.607615829 -1.62105036 -0.194406718 -1.37144697 -0.27419731 -1.42165244 -0.0617006943
-1.24884355 0.697826326 0.487854421 0.418652326 0.0109285219 1.1854924 0.80435437 0.880090296 0.2854819
0.604739726 -0.266393691 0.431031525 -0.624371648 1.00339019 0.109467655 0.635313869 -0.391530961 0.499556214
0.171409354 -0.228524089 -0.655982673 1.10536397 0.657501101 0.260436535 -0.215538278 0.424354464 -0.671042621
-0.310094863 -1.5228864 0.949367523 -0.172598496 0.0401389748 -1.09785604 0.474209607 0.179730222
-0.0538408458 -0.402321815 0.913336873 0.522068441 0.37824899 -0.202222183 0.339859366 -0.588291347
-0.193796918 -1.17628825 0.614549637 -0.337039113 0.154290348 -0.936304808 0.258246213 -0.091358833
-0.906379104 -1.24774146 0.724642038 0.227253705 -0.34295097 -0.987188816 -0.043905016 -1.01483691 -1.15589023
-2.20184231 0.421441108 -0.751839399 -0.812677979 -1.77301812 1.05256033 0.779660702 0.407640576 -0.159089014
0.953287244 0.181026086 0.752690732 -0.22441335 0.574073493 -0.295272052 0.15907523 -0.77499634 0.740179896
-0.25861302 0.0686716214 -1.03176498 0.589697123 -0.632621765 -0.600788236 -1.51357996 0.339742988
-0.562987804 -1.40440774 -2.59289575
    """,
    """
1.26421547 0.634268105 -0.226558238 -1.10437179 0.874714136 1.43928325 -0.0624086037 0.10505753 0.00251199654
0.460754544 -1.1108346 -0.893078506 0.459554523 0.688122988 0.860554457 0.993144572 -0.842527509 -0.535308182
-0.590917885 -0.505687952 -0.123133354 -0.0284059104 -0.0907926187 0.072554566 1.17602468 0.66016376
0.237257034 -0.525764287 0.552773237 0.185396999 -0.535809338 -0.861062586 0.920645297 1.3084656 -0.512070417
-0.358244151 0.312455535 0.782006621 -1.08644903 -0.703418314 0.817890048 -0.0812762603 1.14621329 0.110801771
-0.116957992 -0.641290367 -0.138899252 -0.486898422 0.239911422 0.412346482 0.365674585 0.447458267
-0.563445568 -0.194637582 -0.479062289 -0.0939647928 0.53107208 0.375956237 -0.485035062 -0.912005603
0.697772086 1.0069561 -0.432004809 -0.266492069 0.276471555 0.632047594 -1.24835718 -0.911573827 0.694518685
1.4339726 -0.836486638 -0.0160877947 0.0484505147 -0.373985142 0.143165737 -0.29873535 0.105228938 0.204158843
0.157740027 0.203203931 -0.376027286 -0.132283986 -0.496002793 -0.149378389 -0.152827606 0.611870944
-0.213729203 0.489914119 0.994567811 0.381946951 0.387640566 0.0179731883 0.174273476 -0.21377781 -0.479262799
-0.445176214 0.420860827 0.504311979 0.129401237 0.546826065 -0.291582793 -0.019026788 -0.615109861
-0.0128019238 0.621608019 0.0656664222 0.822149575 0.39093709 -0.429185301 -0.653844118 -0.27702564
-0.254512638 -0.0246301424 0.21947135 0.236476347 0.894518018 -0.893387496 -0.439302206 -0.423866898
0.185154781 0.26520443 -0.00343466317 -0.341960609 -0.403779149 0.443920732 0.524522662 -0.200088769
0.210061371 -0.237530842 0.0210845303 -0.596895397 -0.0175271519 0.089765802 0.722890675 -0.272860289
0.683562934 -0.118007839 -0.393878132 -0.00048986089 -0.063871108 -0.0628668368 0.0335163362 0.064617984
0.397699296 -0.680677414 -0.327620029 -0.371993303 0.196426272 -0.459902227 0.258618385 -0.0615880229
0.702733636 0.655252934 0.21092248 -0.113411807 0.00444542337 0.150669008 0.294947177 -0.118658312 0.397331506
-0.272589058 0.164930761 -0.207873136 0.404572427 -0.34367469 -0.00611508079 0.000154488196 0.483536005
-0.48117435 0.0218392182 0.178452507 0.805725634 -0.848596036 -0.319330931 0.342635423 0.699990749 1.31632411
0.378458053 0.506803215 -0.699470758 1.02365541 -0.242084786 0.093090035 -1.13547683 0.884856403 1.24021351
-0.3235825 -0.236846551 0.3127774 0.53593868 -0.900202334 -0.784760952 0.838169456 -0.425997734 1.16089952
-0.0263910536 0.377524704 -1.0184226 0.495640963 -0.808619916 0.266714215 0.33076632 0.451587468 0.652222395
-0.503839135 -0.382113427 -0.37324068 -0.246996492 0.912822723 -0.507145524 -0.134948239 -1.63665509
1.87691867 0.269648731 0.810028613 -0.870545447 0.185514525 0.38541168 -1.08250761 -1.00899827 0.919968486
1.27530694 -0.347470462 -0.208471686 0.396790743 -1.10917068 0.481802702 -0.937819242 1.13804007 -0.430038363
1.22725523 -0.411576897 -0.324587375 -0.375573009 -0.301523149 -0.341368139 0.268933803 0.269878954
0.190490767 0.292115033 0.857289255 0.522447288 -0.191713557 -0.597898304 0.568300962 0.489871651 -0.628850222
-0.665556073 0.631809831 1.04303074 -0.679403901 -0.432991326 0.362973779 0.937767446 -0.972516477
-0.555667579 0.411188066 -0.0815397501 0.690566123 0.0710475221 -0.128118917 -0.304410279 -0.114340618
-0.31451872 0.106921874 0.29054144 0.185741812 0.307161003 -0.396483988 -0.0328671113 -0.429113358
0.00952686835 0.107174568 0.114457905 -0.984850466 -1.17755234 0.978191197 1.28785396 -0.228538185
-0.0275906362 0.0479955152 0.502920866 -1.49729526 -0.993369281 0.948278427 1.65175688 -0.620889664
-0.0555022322 -0.249551713 -0.578336716 -0.192710415 -0.610879838 0.315629691 0.452502072 0.270818084
0.346409798 -0.575619102 -0.242175668 -0.692572296 -0.32150346 0.1478488 0.737724006 -0.0732428804 0.64962256
1.08822942 0.183446407 0.336425573 -0.22566326 0.684112072 -0.46497345 -0.289752096 -0.800382912 0.441696137
0.571760893 0.00312520517 0.590494633 -0.280976772 -0.230548009 -0.740742743 -0.149623647 0.677414
-0.128202379 0.810636818 0.391883731 -0.0750225484 -0.901346743 -0.0131646097 -0.493168145 0.11464598
0.381131411 0.347753167 1.07518339 -0.898011744 -0.633297741 -0.570508897 0.154841959 0.647093892 -0.518683434
-0.316714674 -1.04355764 1.49292791 0.183485568 0.360649318 -0.340406775 -0.214998126 -0.208537057
-0.708950639 -0.250350028 0.503477812 0.468444169 -0.0621292815 0.361988842 0.134391874 -0.813460112
0.280403078 -0.508111417 0.636869013 -0.275210589 0.607561409 -0.0788847432 -0.62869817 -0.442530453
-0.302860022 0.294384122 -0.121762596 0.00932752155 0.0511530153 0.647668898 0.691300094 0.198959187
0.119717002 -0.130916163 0.209450632 0.0624647588 -0.387427807 -0.286077976 0.145359397 0.299356371
-0.162770987 0.325872332 -0.21997264 0.20158574 -0.57550782 0.172260895 0.378427774 -0.00900290441 0.510097921
0.363953203 -0.339662135 -0.434338003 -0.193236053 -0.0842235312 -0.136561781 0.114464194 0.221168235
0.744972348 -0.770371497 -0.300761938 -0.338508427 0.241223484 -0.0142548615 -0.225571781 -0.633375466
-0.590479434 0.675694406 0.738480031 0.0353575535 0.318584234 -0.433290422 -0.0871154144 -0.854198635
-0.188600749 0.283950239 0.88327086 -0.105308138 0.700222194 -0.398492575 -0.469965786 -0.213143975
-0.258046091 0.199038446 0.280261964 0.229943097 0.550855398 -0.828181684 -0.459491462 -0.448815972
0.0267198272 -0.193404004 0.384346545 0.207750738 0.752437532 1.22187054 -0.0642720535 0.400162816
-0.841247022 0.956822991 -0.56443429 0.460094571 -0.851711273 0.666297495 0.833073735 -0.35947457 -0.236836642
0.0889563411 0.167163119 -0.436139166 -0.359679908 0.441865414 -0.881749928 0.690344512 -0.687817335
0.469526172 -0.99550283 1.3158561 -0.103852361 -0.137528643 -0.0866379514 -0.00592258805 -0.0713946894
-0.275349706 -0.345795482 0.433104515 0.438244611 0.779789746 -0.777283728 0.218216583 -1.28345883 1.52430212
-0.284724742 0.870568991 -0.738641858 0.121247396 0.0935780853 -0.56087184 -0.5555287 0.596196473 0.477930695
-0.0629649907 -0.0508846305 0.161367655 -1.46369898 0.707074165 -0.982478678 0.694293678 -1.00293624
1.78691339 0.0578819588 -0.556180596 -0.631623209 -0.162433907 -0.286102086 -0.128718719 -0.169487327
0.708942771 0.738970995 0.786869109 0.407034039 -0.0858573467 -0.376684368 0.294831336 0.0354994498
-0.139505908 -0.361419946 0.507857382 0.872658193 -0.518482208 -0.256383985 0.092325069 0.391338468
-0.650165677 -0.253451496 0.13482213 -0.332888991 0.175436378 -0.20412235 -0.0847496167 -0.409350216
0.64277041 0.377548933 -0.233482167 0.0912605971 -0.294635355 -0.02284793 -0.382998258 -0.0137250749
0.24042584 0.579861045 0.170520321 -0.130513027 -0.413939118 -0.76997757 0.629220843 0.735129237 0.0638630763
0.0706008896 -0.17127718 0.0663938746 -0.9041816 -0.514413655 0.435182124 0.883749187 -0.253073364 0.284725398
-0.458686113 -0.786153316 -0.0218082722 -0.26188004 -0.0848899484 -0.0113509065 0.874745429 1.05787897
-0.783703387 -0.55841434 -0.466284186 -0.203972101 -0.38449356 0.199506328 0.616775036 1.16647542 0.841101527
-0.0400286615 0.199074864 -0.408520967 0.590039372 -0.392145127 0.167027831 -0.379699588 0.154560238
0.215579852 -0.21134232 0.247104317 -0.184607551 -0.110769391 -0.245639414 0.267181903 0.245506719
-0.606833279 0.30452013 -0.299428701 0.196948647 -0.509208322 0.736041546 0.184038714 -0.412136108
-0.197405443 -0.131316289 0.459901452 -0.363818765 -0.0620409288 0.233872995 0.848505318 0.524543345
-0.608438373 -0.0685826614 -0.75505662 0.958922505 -0.206867248 0.494194657 -0.229889467 -0.183662161
-0.295042068 -0.432621181 -0.100798815 0.165774703 0.159742862 0.0723376647 0.632425964 -0.144390166
-1.00952268 0.159995854 -0.573678851 0.300905645 -0.408390641 1.05229294 0.497816145 -0.736883104 -0.613762259
-0.33601746 0.0404671915 -0.252570391 0.0644860715 0.470132589 0.882985771 0.557210028 0.235659406
0.0555193312 -0.0603782274 0.11607305 -0.078786917 -0.0876058936 0.0342435278 0.0486465842 0.333378732
-0.134454906 0.368300825 -0.232858181 0.132352427 -0.103438824 0.478543788 -0.0818115845 -0.220529392
0.0944138393 0.0952100828 -0.0299766846 -0.0502483211 0.556122243 0.503652751 -0.436926633 -0.0286263637
-0.147883654 0.347342163 -0.381250143 0.144675761 0.301235467 0.875483692 0.0283065774 -0.242230788
-0.289596975 -0.320179999 0.403021008 0.497229695 0.269505382 0.500221968 -0.383769214 -0.127031341
-0.483303994 0.110615514 0.0521353707 0.571761429 0.163474634 0.729357243 -0.443063498 -0.555317044
-0.118864879 -0.089604795 0.00788041577 0.166418046 0.838297069 0.977707386 -0.863022268 -0.525740981
-0.487185538 -0.00951325614 -0.230359226 0.361920238 0.543635726 1.10716999 1.15493 0.76804626 0.0524915829
-0.509909451 0.68215698 0.187113538 -0.417466998 -0.992677629 0.742762685 1.55299795 -0.690137506 0.0150996055
0.0787695125 0.838005722 -1.30145192 -0.690460443 0.709177315 0.0122479638 0.822576165 0.164169028
0.0868200436 -0.730015635 0.0583422221 -0.697844148 0.118179508 0.740926981 0.153698787 0.887984991
-0.708920121 -0.0751408339 -0.743854105 -0.110779002 0.63794601 -0.0226146188 -0.564948201 -1.40487063
1.44325304 0.803267717 0.233976841 -0.603786826 0.107133418 0.752188265 -1.43038058 -0.871716142 0.992472053
1.40992296 -0.654506564 -0.198808447 0.159321874 -0.763413429 0.224056467 -0.71236372 0.780178368
-0.0876927897 0.768060565 -0.163823679 -0.49739942 -0.0977668911 -0.528166413 -0.118373252 0.185107335
0.413795531 -0.0217357576 0.403700739 0.922714055 0.698387206 -0.31513983 -0.606517375 0.355767637 0.77026999
-0.908569932 -0.63964206 0.598042428 1.15378916 -0.897015572 -0.489122599 0.39980793 1.14702511 -1.16285241
-0.584354222 0.343269557 0.0798581317 0.471375734 0.182814822 -0.223254845 -0.124797449 -0.263645589
-0.143978179 -0.0251756497 0.341709018 0.0387106538 0.391613752 -0.357665539 0.135625497 -0.453646928
0.0986343026 0.0747794509 0.476115644 -1.18836069 -1.13372838 0.990026534 1.45348918 -0.53480655 -0.024046449
-0.0308324918 0.74481225 -1.67603922 -1.16272581 0.838999748 1.98845041 -0.764785707 -0.00979006756
-0.29196465 -0.319451153 -0.388635963 -0.393683761 0.307949156 0.52067399 0.0889732614 0.453185976
-0.596325397 -0.0852241293 -0.826321185 -0.316267669 0.151059568 0.828522205 -0.119349755 0.849786758
0.731952488 0.134649217 0.320704043 0.116020672 0.230389476 -0.462361813 -0.296684682 -0.600178361
0.0791605785 0.714998543 -0.0681494549 0.957703948 -0.609386265 -0.057735268 -0.931378424 -0.0215484425
0.555782735 0.0824404508 0.748211145 0.576993644 -0.289804757 -0.833090007 -0.0216337442 -0.39552626
-0.12120004 0.644267976 0.289461851 1.2915765 -1.13158536 -0.422001153 -0.700451732 0.15950717 0.317987889
-0.414863437 -0.298987091 -0.783382058 1.03940868 0.238441706 0.370897382 -0.19622159 -0.433105826
0.0906799734 -0.835304022 0.105476283 0.25026831 0.620957434 -0.260237992 0.501250088 -0.0306735337
-0.718535542 0.148200065 -0.31116876 0.553016782 -0.214809194 0.628804266 0.0934969783 -0.724871933
-0.166422874 -0.353870273 0.318785757 -0.252834886 0.195495307 0.0635275394 0.651858568 0.537495553
0.202557698 0.155610606 -0.0572557822 0.0477370806 0.121549204 -0.453645855 -0.214289755 0.0819825754
0.374891162 -0.280124813 0.387845784 -0.211233601 0.291235149 -0.612394273 0.201865986 0.265918136
-0.00669691153 0.609609365 0.385453552 -0.424438655 -0.390536785 -0.158139065 -0.080079332 -0.173546806
0.190791234 0.132648945 0.746429324 -0.726428568 -0.142306253 -0.500355005 0.255009085 -0.132008001
-0.126394972 -0.600917816 -0.528951645 0.454795212 0.854133248 -0.00688391551 0.410579085 -0.507359028
-0.0522565842 -0.902635336 -0.157947138 0.213233426 0.934048295 -0.176883146 1.01761603 -0.370095313
-0.447400838 -0.0854899734 -0.177478448 0.0279729608 0.355173022 0.191386655 0.689261556 -0.754572332
-0.341559768 -0.577506542 0.0908309892 -0.225736648 0.650914192 -0.0845552757 0.981809855 0.862425506
0.322933525 0.0785332769 -0.619772673 0.451390773 -0.294620246 0.0386267155 -0.699859917 0.517497301
1.18194711 -0.589164197 -0.103153117 -0.147469148 0.421102434 -0.797534764 -0.201961517 0.254766732
-0.535205662 0.321942538 -0.467412502 0.295211524 -0.645885825 0.896500349 0.0265894253 -0.311731189
0.230376855 -0.32067287 0.168789953 -0.48461026 -0.0268497169 0.0702426732 0.520682335 0.414570838
-0.396587461 -0.0510943234 -0.98191005 1.0619874 0.0996445492 0.439235121 -0.417638719 -0.04153708 0.328732193
-0.802535295 -0.37503922 0.493334621 0.745359004 -0.362642616 0.151893303 -0.0441680364 -1.0092634 0.322793245
-0.671390891 0.380749792 -0.539755642 1.34957778 0.411892772 -0.627012312 -0.346542597 -0.353477716
-0.0520923026 -0.270869493 0.00881790649 0.551841915 0.932911277 0.755609095 0.54062593 -0.328617811
-0.31004715 0.103088446 0.265358299 -0.419509858 -0.314942509 0.496509224 0.871620774 -0.575869262 -0.16438368
0.0389330722 0.475181758 -0.796093464 -0.159343496 0.00804301724 -0.0667213947 0.0165580716 -0.0264643952
-0.208162338 -0.181722328 0.393154979 0.486013532 -0.221486241 0.188495502 -0.336598277 0.0437871069
-0.429953367 0.0665352046 0.133599833 0.716849685 0.0732553378 0.0509284176 -0.635795772 -0.602147698
0.501609623 0.825481832 -0.0913817286 0.208788201 -0.175623834 0.210560516 -0.982799649 -0.556244493
0.330634236 1.11710227 -0.342072248 0.361876965 -0.553853691 -0.575019121 -0.203374639 -0.13714692
-0.0949705094 0.103929251 0.853865266 1.10671234 -0.775543571 -0.40698275 -0.542199612 -0.105899744
-0.314986914 0.384656847 0.475690335 1.1485604 0.619449496 -0.0412962027 0.211559832 -0.227100968 0.321057945
-0.420756906 0.128967032 -0.282808185 -0.0260110665 0.484875619 -0.282454669 0.517459273 -0.465881735
0.0772628635 -0.470482439 0.377414316 0.084185183 -0.460592866 0.270818353 -0.117885165 0.0875069797
-0.461774021 0.639044821 0.130672738 -0.573076308 0.0497754961 -0.151562512 0.604958951 -0.519440651
0.128056183 0.0505495258 0.79145515 0.258952677 -0.509538293 -0.00889632851 -0.569924891 0.711029589
-0.138758272 0.519894898 -0.0310783405 -0.384866059 0.00207802141 -0.498604804 0.168632194 0.0449629463
0.373932391 -0.0319129527 0.443734437 -0.165778771 -0.888050795 0.137945309 -0.486810207 0.278307796
-0.307072371 1.00163794 0.336316139 -0.787236094 -0.281796128 -0.463888049 0.155404672 -0.293220103
0.170359969 0.363848865 0.827439487 0.370976001 0.26026237 0.0295649264 0.0525218472 0.0062424168 0.0268074591
0.0225707721 0.151119262 0.0345161036 0.422566056 -0.19330892 0.48677519 -0.28650403 0.309646636 -0.247380465
0.405768782 -0.0513785034 -0.110595159 0.177794665 0.161654085 -0.0894615501 -0.000398361037 0.485434383
0.54110235 -0.43134439 0.116796359 -0.162443146 0.476761967 -0.414214849 0.302823603 0.124352403 0.803269684
-0.0873817578 -0.150625691 -0.244806245 -0.168845013 0.270066559 0.621888578 0.201112136 0.474156648
-0.489244819 0.00410198886 -0.53225404 0.143443823 -0.0153545467 0.68004626 0.120018609 1.09157228
-0.539138138 -0.589663088 -0.0915284529 -0.0882545337 0.0191741642 0.410463989 0.630450428 0.84726125
-0.847332656 -0.281236857 -0.480067909 0.27096802 -0.181738675 0.369301349 0.345213234 0.916976929 0.967505276
0.521218598 -0.25418207 -0.956611216 0.568986654 1.24728096 -0.256956279 0.37247622 -0.22872071 0.433597386
-1.08448827 -0.48698476 -0.0582658015 0.681229651 0.544952691 1.13201571 -0.963618815 -0.376344323
-0.452749014 0.0596716367 -0.552005529 -0.136439443 0.206448317 0.419942468 0.759515464 0.46034953
0.0103866281 -0.328195751 0.126760527 0.366372317 -0.666215062 -0.549193621 0.499161035 0.873950541
-0.456289798 -0.0936776847 0.118679129 0.731385648 -0.888366163 -0.302206367 0.319042921 -0.107778355
0.868615389 0.492889702 -0.512007296 -0.547543347 0.023642581 -0.129231408 -0.0458064526 0.288529128
0.346787512 0.696395338 -0.64528513 -0.108478606 -0.273277432 0.213804841 -0.000331067102 0.139583632
-0.772880197 -0.916474462 0.711067915 1.09785342 -0.315230191 0.149188653 -0.129223302 0.429803878 -1.23843729
-0.700703204 0.658688664 1.54023349 -0.525954723 0.227227882 -0.45729208 -0.504772782 0.0807972997
-0.134124279 0.08802858 0.288215697 0.39487043 0.530999005 -0.680106938 -0.133327886 -0.374711394 0.0415439196
-0.0651876926 0.522223353 0.0253035538 0.792992234 0.482440442 0.145162255 0.444530249 0.134500518
-0.231489614 -0.175777212 -0.20469147 -0.112921722 0.0484772138 0.424990922 0.0404146574 0.572015047
-0.465351939 0.100738138 -0.486396194 0.272527367 0.36464116 -0.0115457904 0.795971036 0.473285407
-0.521070004 -0.530988336 -0.0987382829 -0.052174814 -0.21957691 0.291430235 0.281206995 1.08950412
-0.822040498 -0.539999545 -0.414555311 0.391781807 -0.153027996 -0.167339474 -0.35882467 -0.350493878
0.299412191 0.655352533 0.0596772954 0.333766997 -0.555374801 -0.0686882213 -0.623331726 -0.0384710692
0.0848626122 0.846938133 -0.0790561214 1.01549935 -0.390974879 -0.473607868 0.0116938008 -0.00677113375
-0.0414333344 0.175646588 0.424604028 0.599318743 -0.819964349 -0.337026656 -0.325241297 0.266090631
-0.376346469 0.539135873 0.237485826 0.863609493 0.38439101 0.175502568 0.0930877253 0.0531223752
-0.0720961243 0.336755395 -0.157669455 0.418297827 -0.208129361 0.250374824 -0.101442479 0.558985651
-0.432168931 0.170922086 0.0638200268 0.519347072 -0.420342058 0.157973185 0.14969857 0.762371421 -0.808222651
-0.157366529 0.470964938 0.478434891
    """,
    """
1.15882158 0.874180377 0.408095479 0.0196108166 0.622228384 0.553838909 0.15724197 -0.060214337 0.300685257
0.542479753 -0.160421759 -0.071644567 -0.0175096113 -0.0604478121 -0.126593664 0.073801741 -0.342374891
-0.175131187 -0.39334628 -0.0520444475 -0.624710381 -0.607721925 -0.403856963 -0.0624385588 1.04072475
0.461589426 0.473623872 -0.136598036 1.01624155 0.486831158 0.550808311 -0.0340672098 0.391344786 0.295004159
-0.210574791 -0.336716145 0.526386201 0.627523303 -0.123900861 -0.122055687 0.411447078 0.073632665
0.197556809 0.187485427 0.360434562 -0.0246123206 0.0835675374 -9.45149441e-05 -0.195453048 -0.195125133
-0.30464834 -0.043748986 -0.119705364 -0.00757704582 -0.311703175 -0.0520224012 0.422221184 -0.155034289
0.0957175121 -0.401449114 0.637194514 0.00781309232 0.724464834 0.0218893513 -0.260096043 -0.243413299
-0.526869237 -0.61179316 0.0215550791 0.012108543 -0.0512873791 0.0195858106 -0.229411051 -0.562821567
-0.21642752 -0.414760977 -0.0401817858 -0.25333032 0.229644984 0.162291825 -0.718858063 -0.675919294
-0.739305615 -0.516626894 -0.548948586 -0.340150684 -0.144143373 0.176266819 0.703885317 0.693793416
0.143224314 0.103729911 0.756370723 0.682734668 0.101084605 -0.0365915783 0.296048284 0.467390537 -0.421016723
-0.15716657 0.446200639 0.806976914 -0.34896791 -0.0473256111 0.239494532 0.207763895 0.150824726 0.260972798
0.226187244 0.0108626913 -0.0980380848 -0.0210338049 -0.220916659 -0.0316672251 -0.397475034 -0.0271734856
-0.271924198 0.169014022 -0.479552329 0.07429602 0.229095027 0.0452731848 -0.075068213 -0.276317447
0.422354788 0.145679981 0.353545278 0.131851673 -0.26933828 -0.0139205772 -0.642897666 -0.361008108
-0.097712554 0.246970713 -0.16307126 0.20226486 -0.303637981 -0.313658983 -0.248199463 -0.287285388
-0.103233255 -0.187877521 0.149720177 0.172972292 -0.749033868 -0.473552227 -0.686604321 -0.322937489
-0.569017887 -0.176441789 -0.201182172 0.278308064 0.613130152 0.568185329 0.29726842 -0.0373481438
0.140520498 0.333151191 -0.154221147 0.0583786219 0.231039345 0.570003092 -0.172280133 0.145612597
-0.325213581 -0.122808665 -0.0969211832 0.177709132 -0.398800164 -0.0364250503 -0.249648213 0.264882237
-0.70291096 -0.454232395 -0.153814256 0.260081291 1.2344377 0.741817534 0.944808781 0.317113996 0.979514897
0.435905576 0.566372871 -0.0404829644 0.631723702 0.429763138 0.144625381 -0.0622299537 0.504982293
0.493408233 -0.158497378 -0.100158483 0.573096275 0.200806633 0.566352785 0.477786094 0.281622082 -0.206174567
0.0661818087 -0.102535017 0.00284159346 -0.15301311 -0.10697414 -0.0536855347 -0.280256659 -0.187458485
-0.379172802 -0.139919624 0.679437876 0.0655505359 0.491952181 -0.291886449 0.547358692 -0.0982200876
0.605205536 -0.0731152296 -0.0709042847 -0.210341945 -0.280891597 -0.462749988 -0.00174000917 -0.0655450076
-0.108255997 -0.142287314 -0.0255623572 -0.46835947 -0.034146443 -0.324850142 -0.0684693828 -0.413323969
0.123827867 -0.0508563295 -0.58816433 -0.672813296 -0.614581347 -0.426296502 -0.626792848 -0.523408949
-0.407143235 -0.0596663468 0.894421101 0.351827145 0.560664237 -0.0978771374 1.1504879 0.385439813 0.655374169
-0.0323322788 0.407129139 0.237316296 -0.158494845 -0.389991164 0.61444962 0.583657086 0.0258864872
-0.128967255 0.418888688 -0.00501959119 0.179416776 0.0365227908 0.421626389 -0.0738921985 0.142654166
-0.0203820504 -0.190507233 -0.245095119 -0.28173843 -0.138020471 -0.0575006641 -0.0680529475 -0.213962406
-0.0897926986 0.443992138 -0.32453984 0.294272333 -0.446687341 0.669528365 -0.0869109705 0.756542325
-0.0127618294 -0.17867054 -0.36618948 -0.399416506 -0.640072703 0.0830716863 -0.0379123166 0.0314713717
-0.0115322042 -0.186859712 -0.620136678 -0.135694399 -0.406836122 0.0699067041 -0.422650933 0.344302028
0.0635681227 -0.642987669 -0.814116001 -0.743296683 -0.510239601 -0.446386069 -0.435121745 -0.169353738
0.118296869 0.973874807 0.952662289 0.434482157 0.456597954 0.574386239 0.492105067 0.107477866 -0.122124068
0.433220267 0.61322099 -0.208264902 -0.141425297 0.354238272 0.671509683 -0.344041765 -0.031615518 0.390070379
0.330651462 0.350976497 0.610196531 -0.123272479 -0.198337749 -0.197715104 -0.16029498 -0.223760948
-0.0772185996 -0.244861081 -0.0805561543 -0.406425089 -0.0546500571 -0.537573636 -0.0306070279 0.42249918
0.237653852 0.0836138502 -0.196357071 0.290874273 0.0417411253 0.24954243 0.0283340849 -0.207461953
0.00347628049 -0.505207658 -0.342572004 -0.153781593 0.174289882 -0.355294138 0.0846135989 -0.168378413
-0.210448742 -0.141298935 -0.0860765502 -0.23625356 -0.316678584 0.0344758146 -0.0744415373 -0.668624818
-0.530895472 -0.663244128 -0.385930061 -0.768028259 -0.308127344 -0.424404591 0.0928296819 0.731605828
0.635512173 0.279330343 -0.00701516168 0.874867022 0.654564798 0.379917681 -0.0677371621 0.323654205
0.522294939 -0.341920227 -0.21736823 0.441706985 0.73990339 -0.298753947 -0.0639019385 0.277794898 0.159314439
0.179938227 0.148052022 0.298058689 0.0837820768 0.0884840637 -0.0592316464 -0.235287338 0.0295731761
-0.324599355 -0.0731448829 -0.144713864 0.0768673271 -0.405362934 0.0679131001 0.315394133 0.0431784987
0.03658849 -0.301242054 0.47532922 0.158728436 0.455422759 0.141862288 -0.197017848 -0.0493034162 -0.55864203
-0.40165019 -0.0708518401 0.201059997 -0.112508766 0.110485613 -0.19405815 -0.452298105 -0.138750151
-0.388851076 -0.0519535132 -0.381278783 0.278344244 0.0958210677 -0.724337399 -0.513906837 -0.602637649
-0.405955166 -0.504769802 -0.274316311 -0.152086645 0.304540515 1.00672376 0.34452492 1.26108849 0.428886116
0.430761456 -0.135926068 0.693767607 -0.135054663 0.432725817 0.14814207 0.469486177 -0.0177029893
0.0864773542 0.0956548378 0.0758539885 -0.0987921059 0.40267235 0.0762039497 0.667268336 0.70058167
-0.22116971 -0.480697691 -0.000228387449 0.0145607889 -0.214354545 -0.327439934 0.0491557531 0.30698517
-0.541633427 -0.478174686 -0.288921356 0.0560434088 0.334382117 -0.310930669 0.753763616 -0.213924587
0.369309098 -0.388410628 0.813145518 -0.125167757 -0.18263936 -0.482772768 0.0109183351 -0.415022016
-0.147145092 -0.240694761 0.116728596 -0.0474745631 -0.307627559 -0.594856739 -0.0357936136 -0.0965149477
-0.230575696 -0.527944326 0.0543329678 0.058420036 -0.729412675 -0.804005504 -0.504767954 -0.222573504
-0.628620207 -0.566547096 -0.218093842 0.174575508 0.64218533 0.0265841465 0.971693933 0.0537079833 0.77842021
0.0139159625 0.90199393 -0.016581241 0.304337233 0.0294171069 0.187828302 -0.172233194 0.320297033 0.238256261
0.176783711 -0.0221639033 0.239614487 -0.141202256 0.485357165 0.302568376 0.113942496 -0.282791197
0.289399147 0.208258405 -0.275945157 -0.364217967 -0.117148601 0.2374814 -0.313176453 -0.268925816
-0.221360981 0.234502763 0.27895543 -0.579158664 0.58546555 -0.403620243 0.482892394 -0.383534759 1.11177814
-0.0714493021 -0.235841736 -0.512317061 -0.0770642161 -0.544104636 -0.0182369445 -0.164953113 0.434714109
-0.035037566 -0.271858186 -0.723921895 -0.0380997993 -0.22677955 -0.0107577564 -0.351844013 0.391195893
0.2982997 -0.731022179 -0.828724384 -0.50584507 -0.20067288 -0.405021995 -0.373567224 -0.0869126171
0.255465418 0.70559895 0.72286737 0.863335967 0.681301951 0.249480098 0.0802964717 0.239676699 -0.140077218
0.288294852 0.311117649 0.147981405 0.160089746 0.0258260835 0.326926142 -0.204692453 0.0582240298 0.220373228
0.346797347 0.575137734 0.948111475 -0.338101864 -0.459389985 -0.139864549 -0.0529602505 -0.253913611
-0.234730616 0.0133065796 0.346553952 -0.640882075 -0.26751861 -0.304928869 0.256211042 0.182151109
0.0740303397 0.430371046 -0.0154715749 0.121054858 -0.127287522 0.479321003 0.0519068539 -0.250094384
-0.184393823 -0.248034194 -0.233636633 -0.280805975 0.130395383 -0.188245401 0.214035124 -0.303012788
-0.296398252 0.0123910084 0.047107514 -0.282493263 -0.44960019 0.101877764 0.0959881842 -0.75834769
-0.604068398 -0.372373849 -0.108222798 -0.693217397 -0.295190156 -0.34694308 0.306942046 0.651678979
0.447060913 0.582631707 0.272987127 0.6288324 0.330450594 0.488947034 0.111641057 0.260255247 0.350933433
-0.0243168436 -0.015307446 0.242098019 0.46452412 -0.0703764483 0.0972621813 0.168551534 0.0681458861
0.367909253 0.496571362 0.0483228005 -0.120634496 0.162595972 0.214477673 -0.285450488 -0.151541054
-0.0519541092 0.244330794 -0.332492143 -0.06831038 -0.18020156 0.214257613 0.231474966 -0.244531438
0.363983095 -0.292194098 0.472351015 -0.0938547179 0.766682267 0.144377917 -0.299106121 -0.187893465
-0.317551196 -0.248074502 -0.127450436 0.232950807 0.0493131578 0.243994117 -0.319755942 -0.533779681
-0.120363139 -0.143189371 -0.100848921 -0.350767881 0.321910203 0.37798962 -0.803644538 -0.635072827
-0.442173302 -0.125023574 -0.443616599 -0.303536803 -0.181010038 0.50389272 1.16399503 0.877821267 0.835354686
0.261664242 1.15079641 0.552684367 0.497614324 -0.0992979258 0.619685352 0.496594697 0.0310134366 -0.175700173
0.491695106 0.61261797 -0.214638114 -0.161742955 0.620507479 0.330124497 0.450548381 0.377820164 0.269164443
-0.150218844 0.0017401668 -0.176980644 -0.00209864299 -0.190257668 -0.212991193 -0.154685661 -0.166017428
-0.153163716 -0.36646989 -0.168865323 0.593576133 0.0778914765 0.209747061 -0.328788072 0.673184395
-0.0316588022 0.532883823 -0.148269832 0.00621711276 -0.215120792 -0.384965986 -0.489290446 -0.0419021659
0.067052789 -0.180744544 -0.110905126 -0.0398230515 -0.368739635 -0.222182542 -0.303397894 -0.082892105
-0.458752185 0.0488410182 -0.0438613892 -0.597663939 -0.755706489 -0.644839823 -0.599806368 -0.611281931
-0.542773902 -0.341557413 -0.0818025768 0.955589592 0.441675395 0.422292292 -0.108250394 1.33702219
0.525248826 0.61098367 -0.201453149 0.435849428 0.348403066 -0.296729296 -0.449557126 0.675622106 0.701661289
-0.120470963 -0.142033279 0.373572558 0.0922987014 0.182321474 -0.0628835931 0.571837485 0.0387507789
0.126803279 -0.0422182567 -0.155841038 -0.136686742 -0.384236217 -0.284304112 -0.0362351015 -0.011630293
-0.289131194 -0.0978227481 0.352852136 -0.248012394 0.229664162 -0.611668229 0.769253612 -0.0885804817
0.824976981 -0.0252641737 -0.215652525 -0.328049958 -0.451121092 -0.594110429 0.0177593175 0.070434019
-0.0732450783 -0.0570158772 -0.208952725 -0.571520567 -0.229505509 -0.462354928 0.0763155371 -0.387910604
0.267457724 0.157062963 -0.739687562 -0.711411774 -0.701758742 -0.523674428 -0.454229593 -0.374980509
-0.139036238 0.141789377 0.940458715 1.026847 0.393407196 0.376326919 0.681333721 0.665492356 0.0107290512
-0.151730016 0.448455572 0.606150508 -0.28009966 -0.194147065 0.387977749 0.714572072 -0.409162939
-0.0276057385 0.450093776 0.525525153 0.322808266 0.530104399 0.0530722141 -0.0558019429 -0.254808307
-0.22179094 -0.202085555 -0.0590950027 -0.308608294 -0.153217167 -0.341237664 0.00380232534 -0.55225718
-0.0751778632 0.511765957 0.322552234 -0.000190388455 -0.182408631 0.349531919 0.0825834647 0.185484007
-0.0507656708 -0.125472188 -0.0654466972 -0.558718562 -0.400619835 -0.124893948 0.25025177 -0.425956994
0.0546674505 -0.125831887 -0.18800053 -0.163873956 -0.2121571 -0.303385139 -0.313448459 -0.061741665
0.00356987957 -0.735291243 -0.521983385 -0.724125147 -0.414222986 -0.687246621 -0.319826096 -0.506631196
0.0943360627 0.773225844 0.719241798 0.101222232 -0.0491372719 0.97148627 0.807714939 0.179443032
-0.0446451306 0.354835033 0.543850362 -0.516178429 -0.425691545 0.631835938 0.925704718 -0.31982258
-0.0124328407 0.30529362 0.250609249 0.126198366 0.132177591 0.269619673 0.160751373 0.0807342008
-0.0605206378 -0.259826303 -0.0449937172 -0.451657832 -0.15605101 -0.0985120535 0.282673389 -0.338855296
-0.00171355566 0.302082956 0.0731044561 -0.0462768078 -0.322808415 0.475831211 0.220134512 0.356932074
0.149735942 -0.253867865 -0.0949576721 -0.639984787 -0.404306233 -0.0586203337 0.311451077 -0.101242006
0.092965059 -0.233264476 -0.380256414 -0.251954556 -0.306595385 0.00531787332 -0.30500254 0.237693712
0.057963457 -0.679395437 -0.474332929 -0.76793474 -0.366342455 -0.540146768 -0.134531841 -0.0945299938
0.223916575 1.00938547 0.435561955 1.10697591 0.450689673 0.638157845 0.040022511 0.566574514 -0.119060181
0.428842366 0.182010904 0.290195972 -0.0765768811 0.178061098 0.234263867 -0.0472124405 -0.0742388219
0.372062474 0.138473541 0.586721063 0.70640862 -0.148008972 -0.419697762 -0.100204475 -0.0304090437
-0.21755299 -0.327440649 -0.0653244331 0.164183199 -0.415516019 -0.35748601 -0.26582256 0.0665302128
0.331026912 -0.214683473 0.522536993 -0.264142334 0.420044154 -0.341477931 0.778589487 -0.225649446
-0.195958585 -0.331514448 -0.132508725 -0.382744938 -0.132226676 -0.0729116946 0.0414527394 -0.0659871623
-0.281067252 -0.53557235 -0.0942443237 -0.0916819423 -0.224910706 -0.537697196 0.120982222 0.0826872364
-0.748926938 -0.790750861 -0.57973069 -0.330154151 -0.603271663 -0.465702176 -0.351079017 0.224729672
0.76051116 0.230462819 0.695468366 -0.0187608059 0.966608822 0.221949935 0.921595037 -0.082565695 0.312075645
0.104499757 0.0554532707 -0.141827762 0.44385311 0.422456235 0.12307258 0.0522187948 0.259453535 -0.0492173247
0.300723612 0.294314772 0.18197827 -0.168190002 0.25643 0.119298317 -0.260633796 -0.340128481 -0.154206768
0.0942436233 -0.225325778 -0.23890771 -0.113061652 0.216221914 0.195075139 -0.536847889 0.458757311
-0.569882452 0.644373536 -0.290321678 1.12064075 -0.0513129085 -0.282983452 -0.445258856 -0.228419185
-0.495192826 -0.0256228745 0.00698325876 0.30629313 0.0639132485 -0.253199488 -0.678949237 -0.157515109
-0.172584265 0.0319864489 -0.464871138 0.370252132 0.262327135 -0.78681922 -0.769101977 -0.564592004
-0.19246076 -0.434946865 -0.376806676 -0.0244320966 0.41195336 0.837832451 0.780211568 0.69778049 0.577103138
0.350394309 0.283890128 0.0519234352 -0.0905678496 0.306118131 0.410387158 -0.00650440622 0.0431578606
0.179509982 0.457193583 -0.226598084 0.0374197848 0.206912458 0.379947096 0.607523501 0.707755089 -0.325483322
-0.363741308 -0.148353353 -0.0173335727 -0.223220333 -0.193805963 -0.0235476568 0.175399646 -0.472539246
-0.156365484 -0.229759797 0.209665567 0.282144219 0.15566361 0.23600629 -0.0177711248 0.156501815
-0.0640495494 0.436597377 -0.0393705815 -0.233436376 -0.117038682 -0.316948473 -0.288596213 -0.138335124
0.126596868 -0.212019429 0.150455534 -0.22919327 -0.277799159 -0.0287060365 0.0745247826 -0.298049152
-0.446188629 0.053509675 0.0620231926 -0.804334521 -0.608803988 -0.460954994 -0.227756128 -0.597264826
-0.226735845 -0.21332863 0.405641049 0.669443846 0.620641112 0.520501196 0.324616373 0.730303705 0.440222144
0.357941568 0.127585039 0.175239787 0.371975332 -0.110018782 0.00881873816 0.389377832 0.692102194
-0.129907578 0.164423525 0.182984963 0.101117283 0.30885902 0.481650382 0.132870883 -0.0483905785 0.200092912
0.205756739 -0.296633899 -0.188929409 -0.131106958 0.0665897131 -0.293155044 0.0765467361 -0.268145949
0.284429044 0.230635509 -0.0591964051 0.215912268 -0.174095824 0.447493553 0.0725680366 0.652558327
0.194327816 -0.336874396 -0.133835524 -0.442373693 -0.222267702 -0.109544657 0.383330226 0.0207596049
0.313341409 -0.322375774 -0.401406527 -0.135638714 -0.0541331843 -0.025138516 -0.200327203 0.36462009
0.264538109 -0.793689489 -0.511192322 -0.53526938 -0.269124508 -0.413741618 -0.0249205474 -0.0881088153
0.221449435 1.23050725 0.904828131 0.398793399 -0.25582692 0.64054352 0.510587811 0.129718795 -0.119707085
0.393348873 0.524261415 -0.21686703 -0.215524212 -0.0217407849 -0.241401702 -0.179651201 0.00418850314
-0.279831558 -0.278620064 -0.399356276 -0.157413945 -0.654166102 -0.647890151 -0.514666259 0.0146766072
0.972219527 0.514912844 0.545992076 -0.0611228384 1.16791928 0.527529538 0.532829821 -0.168380409 0.433274806
0.347188711 -0.200310931 -0.278594226 0.577216327 0.612106442 -0.125426263 -0.141141236 0.44693467 0.103935204
0.147374928 0.0781426579 0.436103612 0.0174962152 0.0479514599 -0.00862291548 -0.215368986 -0.111733936
-0.291980177 -0.141971871 -0.0542728938 -0.00859164447 -0.321816623 -0.0686390847 0.389933646 -0.313983828
0.281552583 -0.463578343 0.604045153 -0.185061604 0.818858325 0.0309675243 -0.217746466 -0.239467055
-0.43561092 -0.564790189 -0.0449519195 -0.0249696635 -0.0368455723 -0.0702771842 -0.223708615 -0.511122882
-0.25789243 -0.3631441 0.0443464257 -0.357296526 0.283341855 0.0344379134 -0.688222945 -0.702468932
-0.77478838 -0.555704892 -0.529534698 -0.424548179 -0.247315004 0.102127261 0.810845673 0.859161973
0.227022722 0.127120867 0.808702528 0.738833368 0.162171915 -0.0737559423 0.272472769 0.628562629 -0.44471404
-0.226276606 0.447863638 0.905315638 -0.451434135 -0.085286729 0.282155991 0.310523063 0.16315864 0.356632024
0.155205414 0.114274696 -0.0535221174 -0.0899229422 -0.202614933 -0.0494710766 -0.331458151 -0.139300212
-0.198722839 0.237889335 -0.480419695 0.0876932666 0.269288212 0.088752605 -0.00955843646 -0.209478289
0.383907527 0.165103406 0.37340489 0.1375231 -0.289240956 -0.020072965 -0.562188566 -0.388049871 -0.22237514
0.341997743 -0.17303364 0.141991317 -0.24503684 -0.307826161 -0.265568942 -0.16242224 -0.14475292 -0.214818746
0.17363365 0.267977864 -0.786868155 -0.472304821 -0.734173477 -0.403149754 -0.552415907 -0.0580676422
-0.178767771 0.372197002 0.63765341 0.57095629 0.414295167 0.150315881 0.228313595 0.369575977 0.023245655
0.133362025 0.251169056 0.608025491 -0.249686107 0.173465177 -0.28814593 -0.152722061 -0.136790469 0.312859625
-0.471386701 0.0181737691 -0.193381965 0.357934773 -0.786091387 -0.49619022 -0.243298739 0.354866087
    """,
    """
-0.204366907 -0.237147614 0.223502576 0.487283885 -0.228795737 -0.035988953 -0.122637026 0.186074167
0.00979705248 0.369048685 0.136421248 0.399197549 -0.375255615 -0.00313491188 -0.209032729 0.0913336426
-0.148727238 -0.0124920765 -0.0911267325 0.125603244 -0.456109881 -0.417185962 -0.285324663 -0.334783465
-0.278805375 -0.106477484 0.0197501015 0.268087238 -0.0668106154 0.316141546 0.258948863 0.525732815
-0.194332778 0.123265192 -0.112000197 0.0747285932 0.0189491324 0.307992309 0.196863413 0.389838845
-0.220393345 -0.0223431811 0.142538488 0.168573067 -0.0282474607 0.197576836 0.239625469 0.371442139
-0.264823914 -0.0084739374 -0.187347189 -0.050495021 -0.117896691 0.0108541315 0.0296846721 -0.0509551652
-0.306049228 -0.130790979 -0.0395760909 0.0857007802 0.148354769 0.176232964 0.201381087 0.360313207
-0.194989771 -0.179566994 -0.296579063 -0.131316274 -0.0205666535 0.139041245 0.0481265672 0.0677399561
-0.165560424 -0.273147643 -0.108654954 -0.0412178971 -0.0793724507 -0.0318249837 0.0437850878 0.0652075559
-0.579812646 -0.526060402 -0.437638819 -0.374055743 -0.269024551 -0.250797004 -0.236243472 -0.352439702
-0.169346556 0.115235791 -0.106964447 0.223616645 0.0579207055 0.266727954 0.263565779 0.365332097
-0.0432904884 0.208686963 -0.0846435875 0.168875501 0.116938911 0.182285085 0.0905465484 0.169384211
-0.0720368773 0.118422434 0.0461952277 0.191130772 0.00562588358 0.210641772 0.119460024 0.32770741
-0.170799151 0.0339000635 -0.227441728 -0.0575822294 -0.105550043 0.0335164592 -0.156872004 -0.0597676784
-0.0773922279 -0.0137825683 -0.0561126024 0.0300891865 0.281683028 0.141260773 0.191193461 0.244807065
-0.186985776 -0.154889748 -0.281575173 -0.125363961 0.135124117 -0.00952054746 -0.0292707738 -0.0457159504
-0.129538655 -0.14502795 -0.0020042914 -0.115648329 -0.175042063 -0.00989382342 -0.018208947 -0.0231625177
-0.471253604 -0.397969574 -0.461551279 -0.280581146 -0.359845281 -0.285085231 -0.342994034 -0.362282991
-0.100716956 0.0672869086 0.148215652 0.35873723 0.0699893311 0.148479432 0.00027231549 0.13148576 0.150247768
0.108582057 0.125830367 0.254720628 -0.0996866748 0.044585932 -0.149635583 -0.0980525538 -0.0959910825
-0.0258083586 -0.100837067 -0.0232788734 -0.293836445 -0.397014946 -0.404259324 -0.450847417 -0.396949381
-0.0423883498 -0.176515654 0.195105255 -0.0613985918 0.207884073 0.324905396 0.367072105 -0.162519023
0.0103009082 -0.0678972676 0.166486129 0.0357253551 0.19527477 0.191951975 0.283288866 -0.151553482
-0.0214344822 0.151965037 0.256781399 -0.0891472399 0.0656150281 0.2069107 0.311403304 -0.130395979
-0.0228799693 -0.0166087989 -0.0392193161 -0.181544989 -0.143861085 -0.0257711243 -0.0277694203 -0.131272152
-0.150329858 0.00871979352 0.11977873 0.0946099758 0.145020992 0.325388879 0.307971358 -0.108507469
-0.148093984 -0.0619668253 -0.0565538108 0.0357653573 -0.041172754 -0.0526065454 -0.0298210774 -0.130190939
-0.170307413 0.0160497911 -0.0127876969 -0.0802224055 -0.13328664 0.12555176 -0.0411403216 -0.361104071
-0.358585447 -0.253973752 -0.25791508 -0.315871298 -0.363653481 -0.260826916 -0.524549127 -0.143549681
-0.0820083991 0.0877021998 0.165675044 0.0496437326 0.174240977 0.247164622 0.293472856 -0.0112357857
0.0868611485 0.00140950305 0.0677819028 0.175829098 0.155230775 0.225015193 0.155981466 0.012826439
0.0986114517 0.232538834 0.173979148 -0.00234894943 0.0720197856 0.178570956 0.155766219 -0.0711139441
0.0441278554 -0.0532014854 -0.15363197 -0.0836941525 -0.0638086498 0.041282516 -0.153503582 0.0231940877
-0.104285784 0.150761202 0.0437350832 0.179538772 0.0550447963 0.174368441 0.143002987 -0.0279657003
-0.192501649 -0.146525055 -0.129469082 0.203815758 0.014193723 0.0314819068 -0.148740724 0.00853394344
-0.249198526 0.181946695 -0.0832998604 -0.058571104 -0.131009087 -0.00543770473 -0.104488671 -0.333781153
-0.366700679 -0.328528911 -0.400105715 -0.231308177 -0.434944987 -0.235706255 -0.581394732 -0.149276912
-0.0561253875 0.0513532534 0.220651686 -0.0150000285 0.177090347 0.216435596 0.356076896 -0.0735230744
0.142617911 -0.0264844205 0.126007333 0.0653115809 0.123174109 0.145638824 0.151789322 -0.0864964873
0.0855988488 0.164445788 0.264753968 -0.00527177891 0.11624708 0.136342943 0.205654681 -0.0586326011
0.112829253 -0.150671646 -0.00760808215 -0.189539075 -0.039407298 -0.0618573241 -0.029770365 -0.0532674268
-0.00300104707 0.0856469348 0.186456472 0.130348712 0.098243244 0.195567578 0.252690792 -0.103178158
-0.115637079 -0.174998909 -0.0374687761 0.0702982172 -0.0917779878 -0.0905317664 -0.0435543768 -0.0862215012
-0.15251109 0.0983027071 0.0105314935 -0.134174481 -0.0625074878 -0.0159436911 -0.129719272 -0.366349876
-0.310466528 -0.237804919 -0.312895954 -0.380748421 -0.346152186 -0.375880808 -0.503806412 -0.00777643966
0.10929662 0.086059317 0.194204375 0.113299407 0.17298995 0.204031676 0.246545523 0.095749639 0.194330245
0.0160749275 0.0367707238 0.18227981 0.125790149 0.0969146416 0.0306096468 0.10137707 0.150498763 0.145360827
0.145800516 0.020487966 0.100099504 0.0951024443 0.0970273763 0.041052673 0.100633748 -0.0921783298
-0.101391666 -0.111295626 -0.0658740997 -0.210631162 -0.265191734 0.0343620442 0.000318060862 0.138699785
0.00935378112 0.286114186 0.0750284418 0.066859901 0.0705707446 -0.0376998708 -0.162353486 -0.128064185
-0.198890492 0.206945658 -0.0592616685 -0.0337716974 -0.108975217 0.0106962612 -0.128453568 0.0948132277
-0.0527663492 -0.0574080981 -0.104531355 -0.0330074392 -0.111511618 -0.25396207 -0.263332665 -0.346845895
-0.40319401 -0.297543854 -0.386828691 -0.436939895 -0.591335654 -0.171940506 -0.109087206 0.075840503
0.217848703 -0.0539247468 0.154769465 0.281065375 0.304936528 -0.0202152357 0.0944726467 0.0740991458
0.176579073 0.099321492 0.140792325 0.193892553 0.247858405 -0.0759222284 -0.0283977501 0.184577793
0.290221035 -0.0945892036 -0.0612829477 0.177811563 0.252433866 -0.210418001 -0.018457327 0.0254108105
0.0126126986 -0.163240865 -0.126064941 0.0451370589 -0.00473471684 0.00509118056 -0.0920416936 0.183705077
0.0912069976 0.112557195 0.0777115598 0.224150851 0.248480126 -0.144980952 -0.192191601 0.0480108224
0.0210820828 0.0486878082 -0.0923518389 0.00551106455 -0.122107163 -0.0758649856 -0.264612556 0.21818921
0.0355042666 -0.169776097 -0.197966367 0.0923898667 -0.118653432 -0.443636894 -0.410450488 -0.189005703
-0.183023557 -0.368736982 -0.471497953 -0.397332221 -0.387060612 -0.012080661 0.0240177028 0.188431188
0.119430117 0.119104579 0.0545825623 0.242673978 0.271878093 0.0937876478 0.134623155 0.0423098132
0.00985533744 0.181918293 0.137047768 0.168910459 0.113204211 0.016755417 -0.0635903999 0.313509315
0.150994912 0.0215297174 -0.0451540165 0.142831132 0.160082668 -0.00986681506 -0.0157912709 -0.0182556976
-0.0169795454 -0.0472735912 -0.134404674 -0.0258907415 -0.157978937 0.100798905 -0.102417603 0.260731339
0.0765937492 0.12684387 -0.073319681 0.206613824 0.0422933251 0.0101948464 -0.203739285 0.114021361
-0.131096303 0.09081541 -0.138246924 0.00938721094 -0.189658001 -0.0137562016 -0.208554134 0.328934878
-0.0357736871 -0.158428818 -0.243909582 -0.0830507874 -0.236870244 -0.315459728 -0.435386598 -0.21408467
-0.325364083 -0.388116032 -0.390398324 -0.379061431 -0.479554087 -0.0823542029 0.072875075 0.129387915
0.240289897 -0.0936467946 0.0983565003 0.185606569 0.283850163 0.0880514756 0.111642212 0.0367046669
0.157514602 0.0819845572 0.0752070248 0.0954077467 0.200095788 0.0594612733 0.0786852464 0.244869143
0.242083728 -0.112672098 -0.0271799006 0.120628066 0.145782426 -0.149615407 0.0573389865 -0.0639035031
0.0179476272 -0.26163587 -0.189765409 -0.11832048 -0.0793307871 0.0369822197 -0.0315003172 0.249959797
0.171833858 0.113524854 0.053576842 0.126480862 0.172808915 -0.0056507038 -0.0902743638 -0.065235734
0.0373351015 -0.0144460751 -0.0914078131 -0.0751084313 -0.0730872378 -0.0546892136 -0.162469387 0.218669623
-0.00173771009 -0.239615306 -0.188378036 -0.0394496843 -0.174162582 -0.394720048 -0.386496007 -0.192336127
-0.244321913 -0.420086473 -0.435371101 -0.317682177 -0.450615019 0.0672517642 0.0758449882 0.111011803
0.149040058 0.132200897 0.0909359828 0.141871497 0.20431371 0.146344349 0.235793129 0.0164874326 0.0363995843
0.205709726 0.178344861 0.103776686 0.117967457 0.120431736 0.156214356 0.254020602 0.107816465 -0.0408736281
0.0445025489 0.079373844 0.058588855 0.0491212271 0.114134632 -0.0381048061 -0.0365867354 -0.124174938
-0.0987503156 -0.100375094 -0.113140449 0.211981699 -0.0320506021 0.302598238 0.115453772 0.115238763
0.0163127817 0.169670925 0.03346847 0.0256481804 -0.162496537 -0.0434530526 -0.0771843344 0.0731102675
-0.129498929 -0.0586349703 -0.223490819 0.0297775399 -0.110437714 0.225005582 -0.0446322039 -0.18185246
-0.261647254 -0.120476156 -0.236734867 -0.273334056 -0.337756068 -0.281674296 -0.328277081 -0.314353973
-0.401818216 -0.34685573 -0.566209555 -0.130966529 -0.00676815817 -0.0151256341 0.0435063876 -0.00835016742
0.145175949 0.167160094 0.271024317 0.0147384685 0.170303121 -0.0471072085 0.0860600546 0.166709691
0.204880536 0.138246283 0.126921833 -0.0310098175 0.0112289703 0.129494518 0.153843343 0.0532412045
0.0527888387 0.116733946 0.137331858 -0.0148130832 0.0443478711 -0.0999299139 -0.0896153376 -0.00658911886
-0.0535920151 -0.0388498902 -0.157264039 0.022186745 -0.128421172 0.107268989 0.0623321533 0.249261275
0.112826765 0.200100198 0.120196052 0.00118308282 -0.187672466 -0.0833141208 -0.167298898 0.203117952
-0.0317269824 0.0288594738 -0.110206552 -0.0331204757 -0.145410642 0.0952263921 -0.0492523573 -0.0231698696
-0.161280796 0.0290668923 -0.161539972 -0.232278377 -0.3521882 -0.253077418 -0.351607263 -0.19285588
-0.353736758 -0.241996735 -0.572051823 -0.0401123017 0.00232913694 0.0250743758 0.0329362787 0.137976483
0.128415227 0.184913322 0.13911745 0.163187802 0.147645369 -0.00514389202 -0.0277286116 0.354274482
0.150715575 0.14360337 -0.0042723259 0.0976226032 0.0664123893 0.161852598 0.0942252576 0.0867457092
0.104173705 0.0703443661 0.132054478 0.119133033 0.0342978463 -0.09379296 -0.213406339 0.0410346985
-0.025429409 0.0275778547 -0.214152381 0.122393012 -0.0985447243 0.104573593 -0.0843776464 0.357966214
0.129066139 0.139600694 -0.0547282733 0.136123702 -0.19621478 -0.162760779 -0.279396385 0.372972369
-0.0514175929 -0.0323202871 -0.243653253 0.00110680237 -0.139771 0.0835606903 -0.178318545 0.109030679
-0.12084759 -0.0347295143 -0.255106866 -0.199074373 -0.3488397 -0.295542181 -0.505210876 -0.124267027
-0.38388598 -0.181612656 -0.605112553 -0.0572903566 0.0280235503 0.0564250872 0.117625527 0.130577773
0.130845711 0.119037896 0.155027255 0.154017419 0.102518953 0.0085387025 -0.0179736707 0.22909607 0.139376715
0.03612772 0.000583385525 0.110984303 0.145447388 0.251316816 0.0802686214 0.0357243754 0.114535175
0.025984725 0.0361331888 0.141257733 0.1752882 -0.0169176254 -0.117021084 -0.0474161506 -0.0199416429
-0.0766926184 -0.296149164 0.16924493 -0.0171232335 0.227906838 0.0074260598 0.278950542 0.0435983874
0.153409019 -0.00933719054 0.107899144 -0.0701454133 -0.117019974 -0.214818642 0.231714889 -0.154530168
-0.0755373687 -0.234698206 0.112069152 -0.0926550031 0.115472734 -0.128869846 0.0401270054 -0.0825073496
-0.11591579 -0.328527659 -0.107745029 -0.224187657 -0.265490144 -0.450696319 -0.227312297 -0.308124036
-0.419605494 -0.655525684 0.0786423609 0.0946823284 0.0619661361 0.0747308657 0.216499105 0.108921126
0.0652549639 -0.0111542651 0.223289624 0.168491989 0.003342096 -0.134902224 0.370135099 0.065682739
0.0952072069 -0.0516592376 0.309646308 0.164940223 0.158467591 -0.00522149773 0.0823659301 0.0894572064
0.0376056507 -0.00703385333 0.253051132 0.113284893 -0.160773873 -0.177270636 0.0200824421 -0.0337272771
-0.201267377 -0.423887253 0.203517526 -0.0420908071 0.0975968167 -0.113335386 0.366452813 0.024077272
0.0657780245 -0.0754046217 0.1229157 -0.207288101 -0.139169484 -0.277078688 0.332063258 -0.0571588427
-0.0211128742 -0.312895805 0.156368926 -0.0890504122 0.0661114454 -0.203650758 0.0580183975 -0.101380475
-0.0609494671 -0.21209769 -0.151189208 -0.226598531 -0.317759693 -0.497878671 -0.141491398 -0.366021305
-0.433689654 -0.624557912 -0.03403382 -0.0201523919 0.000302651111 0.106523119 0.100270294 0.0326526314
0.194210708 0.256090134 0.0786613375 0.100529298 0.101589568 0.0295055863 0.167253345 0.106486268 0.162951529
0.138439164 0.0502043068 0.040156249 0.207998678 0.156482294 -0.0134425368 -0.0404066555 0.113116138
0.0946547613 -0.0106856208 0.025804203 -0.0118071074 -0.0512373261 -0.0777360722 -0.1238368 -0.00742579903
-0.157916635 0.119968556 0.00735335937 0.258156091 0.0941394344 0.0909623653 -0.0337426402 0.195746243
0.0548157096 0.0350581221 -0.143992409 0.0174204931 -0.139156356 0.131814554 -0.0785272643 -0.0250012465
-0.275057107 0.0337144248 -0.129873767 0.298488617 0.0641421452 -0.0344327055 -0.176801145 0.0194936823
-0.201304495 -0.205417112 -0.4061957 -0.183510333 -0.181139112 -0.260593951 -0.395570487 -0.385940194
-0.61611867 0.0487870388 0.0596380606 0.119637862 0.0786057636 0.206920862 0.0422315896 0.208079129
0.168303266 0.129893407 0.0375540368 0.060731709 -0.0386709236 0.321131527 0.15256083 0.0927427262
-0.0441253856 0.0789814517 0.0179985389 0.262304366 0.116989255 0.00256822049 0.0254009459 0.112732194
0.0674083531 0.0722481534 0.0388127565 -0.0782049596 -0.135351241 0.0644154474 -0.194133088 -0.0378093794
-0.19117181 0.17619361 -0.0718954727 0.233817965 0.0198923219 0.191864729 0.0439225808 0.201602131
-0.0236581564 0.152791321 -0.205573708 -0.0140111707 -0.256711334 0.254764676 -0.202077061 0.0410280749
-0.417257041 0.0547560528 -0.238003314 0.317427784 -0.117986567 -0.113211036 -0.182530105 -0.0254462361
-0.2228221 -0.16037105 -0.381866455 -0.322270304 -0.47021395 -0.200135961 -0.449924409 -0.243025362
-0.650352895 0.0889918283 0.0380768217 0.141129121 0.150239274 0.0966165587 0.0494659729 0.0671842396
0.102522433 0.110718414 0.117046639 0.0296287593 -0.0212816317 0.219783753 0.0167191382 0.00410994608
0.068072021 0.261659563 0.144158036 0.264520973 0.133477494 -0.0509403199 -0.0626316145 0.023490848
0.00975764729 0.0546828024 0.122963667 -0.0045299856 -0.100931257 -0.134388059 -0.141042605 -0.164418265
-0.162882447 0.178960055 0.0298562739 0.255553842 0.0603079163 0.121303663 -0.00542802829 0.152402088
-0.0549957119 0.168088913 -0.0595818795 0.00963164773 -0.15073593 0.116475746 -0.11375355 -0.114420362
-0.24960047 0.0731321573 -0.134609103 0.221925452 -0.0389387496 -0.119148307 -0.282508105 -0.0595771372
-0.397880942 -0.150550023 -0.345799416 -0.153495595 -0.313918501 -0.315980881 -0.456226885 -0.405532867
-0.60821867 0.176887855 0.0386571065 0.0276879072 0.0246769041 0.170312017 0.0465846062 0.140644282
0.0298519153 0.232242256 0.144331768 0.0765942112 -0.105789818 0.306181431 -0.000726851809 0.0891353264
-0.0320398249 0.261350721 0.190463811 0.256907642 0.0428353064 0.0495918132 -0.0412306935 0.04618733
-0.147071704 0.117837161 0.144857347 -0.0466441624 -0.0779718161 0.029629888 -0.144897297 -0.179684997
-0.396625698 0.274474502 0.00920865871 0.262239546 0.0339651927 0.252594739 -0.0359581746 0.141603336
-0.0383715257 0.18422322 -0.158444703 -0.0693329051 -0.211508542 0.249165431 -0.223178968 -0.0419389866
-0.363620847 0.131401598 -0.112081446 0.168459713 -0.0706753805 -0.0163990706 -0.205194935 -0.0892919973
-0.329967499 -0.151521683 -0.295202404 -0.334101528 -0.403590739 -0.362527966 -0.400208056 -0.242178604
-0.647385836 0.0153295016 0.00589478062 0.0453433841 0.0600749664 0.157314405 0.18752408 0.0506015308
-0.0210546199 0.137702957 0.0617240556 0.0624452792 -0.0417154357 0.259107828 0.185362056 -0.0584878512
-0.101785377 -0.0316049419 -0.0409454741 -0.131678581 -0.299050122 -0.168805659 -0.259034812 -0.29985106
-0.576906681 0.0949134231 0.0724622309 0.0373953544 -0.0234577954 0.136621565 0.0655857101 0.10374929
-0.000526413554 0.320111841 0.254655659 -0.0111837164 -0.0616258793 0.257094383 0.0863553733 0.0415483303
-0.165115401 0.256996185 0.197699845 0.18435666 0.101197034 0.107147433 0.119045712 0.0268645789 -0.125896528
0.23917228 0.218292564 -0.0324943438 -0.140881285 0.0055461172 -0.0633419529 -0.127234325 -0.368414491
0.182275012 -0.016511308 0.196887136 -0.198323786 0.35849306 0.0398452245 0.0517532751 -0.140972182
0.132926807 -0.0845369846 -0.10229481 -0.205570281 0.285791248 -0.0978112593 -0.00129378273 -0.307704091
0.138952658 0.00408870215 0.146253303 -0.133124515 0.0495889336 -0.167434514 -0.0558545478 -0.375363052
-0.0718002468 -0.223868653 -0.314659983 -0.451377153 -0.0985141471 -0.469798684 -0.395696074 -0.529645085
0.248610035 0.162741631 0.023824634 0.0951249301 0.174501836 0.087193802 -0.0861859396 -0.048262883
0.314484656 0.341059148 -0.0343980119 -0.0107695051 0.145348847 0.120441735 -0.025155263 -0.183223486
0.331255764 0.28153792 0.205018178 -0.0296514966 0.0300954767 0.130723104 -0.100602023 -0.127440229
0.202783987 0.277417719 -0.135950804 -0.110760853 -0.0383280329 -0.213006809 -0.415926784 -0.278295279
0.253380716 0.0634221807 0.0994035378 -0.0512473434 0.187375307 -0.00345154316 0.072512202 -0.0376950204
0.202845439 -0.0757852197 -0.170633376 -0.223840088 0.166012779 -0.132914737 -0.121052817 -0.181694016
0.274317622 0.0472941995 0.0449236408 -0.119366929 -0.0325640216 -0.103213638 -0.263518572 -0.14535597
-0.127916083 -0.267567366 -0.304579914 -0.43187207 -0.281198502 -0.377592802 -0.376051277 -0.595388532
0.23607713 0.165344238 -0.0482085608 -0.159012213 0.427319765 0.24471271 0.0369306467 -0.0787746683
0.252438009 -0.0996263325 -0.0560090952 -0.210112959 0.260679454 0.244541943 -0.102705084 -0.199483261
-0.241898328 -0.0655492395 -0.164453715 -0.485184669 0.0387345217 -0.379089475 -0.457408488 -0.538885534
    """,
    """
-0.927140236 -0.641242504 -0.465241104 -0.210474804 -0.314528167 -0.301311433 -0.452997535 -0.212914571
-0.193666682 0.124684259 -0.126827836 0.127200425 -0.140003517 0.19242157 -0.0985583141 0.212150156
0.0178721715 0.283147395 0.0796282217 0.307997257 0.173179701 0.218243539 0.399649948 0.54864949 -0.701981604
-0.581359744 -0.500675499 -0.476697564 -0.234246239 -0.273624003 -0.253003061 -0.252182811 -0.176143348
-0.0196251646 -0.268997371 -0.248343572 0.124227814 0.0534672961 -0.020399997 -0.178573057 -0.250388861
-0.208206877 -0.280401409 -0.0783645064 -0.160923779 -0.0286200773 -0.0533027723 0.0162110198 0.0951500461
0.28018713 0.0589661933 0.117757358 0.187938944 0.192528188 -0.0323884375 0.177124918 -0.275143385
-0.571736872 -0.00302972761 -0.248894274 0.0644178838 -0.180133358 0.284372687 0.0587418675 0.100657046
-0.019456597 0.192966133 -0.00300145708 0.353735983 0.081338577 0.392567277 0.179959968 -0.0876307487
-0.15407449 0.152871728 0.142120019 0.107951075 0.0910718888 0.409538984 0.250042498 0.283827245 0.155463532
0.353362501 0.249157682 0.261468798 0.285761535 0.444554299 0.383830667 -0.449940234 -0.330244988 -0.562491357
-0.462214559 -0.213622123 -0.133386686 -0.371234059 -0.361208797 -0.0487405993 0.0408951305 -0.2923868
-0.192326084 0.0502041578 0.259618014 -0.342398763 -0.252527356 -0.0916353613 -0.0407117531 -0.168596312
-0.146165907 -0.0104502598 0.0237038694 -0.142463565 -0.195460528 0.350783646 0.27256009 0.0239990596
-0.0141828023 0.280885726 0.267961055 -0.175848901 -0.100850783 -0.214383066 -0.280153066 -0.214049503
-0.202253118 -0.0333065726 -0.0766519904 0.0650555268 0.0100716827 0.0925945938 0.210914761 0.0440606028
0.0495257825 0.223277092 0.304014742 0.118677922 0.149314284 0.157887757 0.0348162539 0.206157073 0.0283631496
0.190162852 -0.0237929001 0.250850976 0.0818664134 0.332216918 0.330679774 0.272563279 0.190591827 0.291501611
0.232586369 0.324770361 0.137839824 -0.436291695 -0.256027192 -0.412431628 -0.40057534 -0.0022336836
-0.00560353603 -0.161577106 -0.116432406 0.00651696837 0.070555836 -0.252860695 -0.223909736 0.294181585
0.184926346 0.192163259 0.22806713 -0.0347450376 -0.013488058 -0.0519263558 -0.105589613 0.466481477
0.285826683 0.014147168 -0.0679982156 -0.756417751 -0.550301492 -0.593256235 -0.357050091 -0.616871595
-0.360578775 -0.307061821 -0.194057122 -0.383494854 -0.219869882 -0.142905056 -0.0910071507 -0.216984287
-0.0707039833 -0.184719801 0.0221474748 -0.522236228 -0.151952684 -0.209226355 0.161118031 -0.437614828
-0.0862549096 -0.123350024 0.149841368 -0.0971004963 0.239459723 0.0943251848 0.377730519 -0.0189862829
0.177434117 0.0335298777 0.243171513 -0.580062211 -0.467408001 -0.132590517 -0.0299039315 -0.263204306
-0.189072087 0.110800408 0.10525208 -0.123098455 -0.0720682889 0.287337989 0.0776944011 0.062076427
0.0503925458 0.345040709 0.275256455 -0.270216852 -0.0442870744 0.204169765 0.366635531 -0.165569261
0.0455526561 0.257143676 0.475041956 0.220584542 0.301461458 0.414521247 0.510544837 0.103651218 0.303397894
0.405600816 0.502105176 -0.594214737 -0.529358864 -0.374441326 -0.422492355 -0.390039742 -0.315475225
-0.288660705 -0.266642511 -0.170473456 -0.0971349329 -0.145323098 -0.250828475 0.0120180259 -0.0768836215
-0.0346426591 -0.133471549 -0.296122462 -0.12696588 -0.231294781 0.0052284291 -0.242747232 -0.034024816
-0.101307616 0.0539322682 0.157656714 0.274167269 0.146130353 0.221916169 0.177735627 0.199839666 0.0284543466
0.0766347423 -0.2806499 -0.378690481 -0.0180011578 -0.0855555087 -0.134950235 -0.108892679 0.26529181
0.102745295 0.0582022816 -0.0655814782 0.250044018 0.035329774 0.295550674 0.0371754356 0.384740949
0.100108683 -0.090423584 -0.0648269579 0.189411089 0.258194834 0.00956856459 -0.00222658226 0.347840697
0.344092071 0.307254761 0.193476558 0.445915252 0.36078763 0.250809073 0.193107843 0.496188462 0.352213472
-0.740165472 -0.300148189 -0.528935134 -0.220092714 -0.546924114 -0.247151643 -0.443959594 -0.119517423
-0.272176772 0.0784825832 -0.287299186 -0.0314778052 -0.149977833 0.163266405 -0.263504893 -0.0351232141
-0.219925448 0.0254828501 -0.140884355 0.127160072 -0.372455388 -0.0758573338 -0.248906672 -0.0286398325
0.209650561 0.34145388 0.0533772297 0.199888244 0.10231398 0.269467026 -0.095050931 0.0694200173 -0.369974554
-0.14976795 -0.0835560188 0.0678785741 -0.282806128 -0.0390538573 -0.0268985219 0.139064953 -0.0582320131
0.146799818 0.0305525027 0.154952258 0.0523576066 0.242590547 0.140213758 0.199298918 0.00635408051
0.105610467 0.26131314 0.284806997 0.00120805751 0.0151665378 0.197849303 0.209417418 0.369904667 0.255924374
0.344989538 0.342975885 0.232336342 0.286269903 0.277793318 0.259204358 -0.428938091 -0.325615227 -0.51041019
-0.321820199 -0.287860096 -0.199675709 -0.390889376 -0.347612888 -0.0350222103 0.0782164484 -0.288639367
-0.0993088335 -0.0286245067 0.128040686 -0.320350558 -0.167689398 -0.0470745787 -0.0207064897 -0.101461418
-0.133318096 -0.117224671 -0.0688518509 -0.232643038 -0.178456008 0.353272051 0.348849624 0.192500859
0.0880743638 0.219056085 0.0771380663 -0.205421254 -0.145614058 -0.198042616 -0.19517155 -0.0940853432
-0.117510252 -0.0373819284 -0.115276836 0.00919160806 -0.000347891502 0.134785756 0.106209427 0.149787411
0.097506173 0.14857994 0.194189399 0.17489554 0.0816632733 0.136145294 0.0150301345 0.175125495 0.112327583
0.0734111816 -0.0140846465 0.216172919 0.0395843126 0.482621163 0.219968304 0.452721655 0.187807441
0.237781346 0.192168936 0.294878036 0.0166497771 -0.713083625 -0.541142941 -0.316303432 -0.219221994
-0.644545615 -0.51889801 -0.212853894 -0.194264099 -0.225928754 -0.194390565 0.0475397259 0.0550089218
-0.231381446 -0.238358602 -0.0351826325 -0.0806281716 -0.46418196 -0.0718163773 0.010403458 0.351236582
-0.47054252 -0.212724715 -0.130101323 0.169143319 -0.0206735078 0.142444268 0.289925456 0.491521686
-0.229261428 0.0219630804 0.0889827833 0.238435417 -0.259181768 -0.315570772 0.0791459605 -0.0311666634
-0.204266474 -0.262712151 0.0621604435 -0.00297041843 0.176873714 0.100819916 0.381258458 0.181328669
0.199140698 -0.087493293 0.245715111 0.0357490294 -0.0199289061 0.108255245 0.321138591 0.500650823
-0.0983793736 -0.0482858643 0.0808414221 0.324617296 0.33600226 0.386126041 0.487303525 0.564224482
0.0727091655 0.134763807 0.219431251 0.254347742 -0.388548255 -0.46789524 -0.258273751 -0.260365188
-0.430427104 -0.430211157 -0.137377888 -0.361529261 0.0269834772 -0.139493272 0.0554986373 -0.107800715
0.0530724749 -0.227779493 -0.101606183 -0.243732944 -0.19801186 -0.119815692 0.0696240664 0.0751660317
-0.31845516 -0.277864009 -0.0702805296 -0.0545673445 0.118455857 0.158683985 0.31471163 0.399057955
-0.0476210788 -0.153612167 0.0120546762 0.0874313638 -0.0549271256 -0.268337816 0.140221313 -0.138623789
-0.00298689026 -0.287425041 0.0634906366 -0.160493538 0.234050915 0.0141349714 0.344083637 -0.00507563958
0.249480382 0.0130875502 0.166657493 -0.19449015 0.0609984845 0.0749488547 0.323372662 0.258949667
0.0619670339 -0.051249221 0.184165627 0.137670532 0.384875685 0.272344798 0.413859099 0.331483722 0.224801958
0.0545144007 0.29011786 0.103535548 -0.527794063 -0.279125214 -0.290686965 -0.0922976807 -0.537725687
-0.402462035 -0.3831411 -0.193962395 -0.123337507 0.0608980916 -0.117831357 0.0555733629 -0.266691983
-0.149099797 -0.27999258 -0.0744715855 -0.167370722 -0.0317684971 0.106517576 0.261478364 -0.403880358
-0.257283598 -0.155797422 -0.127139792 0.24981679 0.153546959 0.363825172 0.30115819 -0.0837229714
0.0171300955 -0.0135513134 0.0537996367 -0.0746348128 -0.0740536079 -0.0185987186 -0.0238771364 -0.135592863
-0.180576608 -0.188933358 -0.14549683 0.204341039 0.16693233 0.175214961 0.113683753 0.0499221273 0.118890867
0.0719940364 -0.144831762 0.238018885 0.172698796 0.386652648 0.223997369 -0.0575378165 -0.0879233032
0.0510113128 -0.00839832705 0.456921786 0.294372022 0.450587034 0.322459996 0.182865739 0.0120011279
0.235811293 -0.0911786854 -0.293628573 -0.285316974 -0.269080967 -0.29941985 -0.454652786 -0.399734169
-0.407151788 -0.406823009 -0.00198190589 0.105233349 -0.0866723657 -0.0486321859 -0.0469549857 -0.111921012
-0.260526538 -0.317510158 0.0793165416 -0.00671070442 0.159803405 0.0682524294 -0.236485839 -0.390945584
-0.14242655 -0.297045261 0.36542806 0.177062213 0.395076573 0.0900749117 0.00401026849 -0.249012217
-0.0174371786 -0.242479876 0.0212196559 -0.0356517062 -0.0147024393 -0.157549083 -0.0333659984 -0.248557895
-0.0568453185 -0.196952149 0.353777319 0.150847629 0.112914167 -0.00474876678 0.0790684745 0.0527276099
0.00815208163 -0.154120862 0.236177415 0.0866642892 0.331936687 0.064810887 0.106224589 -0.120365523
0.205680788 -0.219673678 0.417370528 0.125982419 0.486194074 -0.0031421457 0.221602827 -0.0917431489
0.11266204 -0.272945791 -1.01263046 -0.685786545 -0.598506093 -0.401381314 -0.491004109 -0.315286547
-0.2079449 -0.106723405 -0.503275573 -0.254411668 -0.298754275 -0.0427260026 -0.141652033 0.00986642018
-0.0300206318 0.0792482346 -0.485386193 -0.240579322 -0.230463043 -0.0567665286 -0.276708394 -0.101600751
-0.00164247293 0.0799306631 0.0521249063 0.160858259 0.0897573456 0.176084489 0.115949124 0.192819059
0.131260291 0.00168071582 -0.575505257 -0.438343197 -0.150183782 -0.0590500236 -0.266771197 -0.0603540652
0.227896318 0.22177574 -0.141324967 -0.0610603765 0.12904565 0.160916746 0.181148499 0.0868347585 0.347762197
0.415066451 -0.16214633 -0.0800801367 0.181653768 0.207410157 0.071618624 0.115320593 0.393520653 0.376089603
0.307529956 0.178472638 0.399126917 0.394378722 0.358208448 0.232202262 0.572101593 0.415503621 -0.729438782
-0.50515151 -0.49559322 -0.42956841 -0.379715443 -0.233295247 -0.180185512 -0.127145961 -0.16800794
-0.159390584 -0.146446556 -0.218022123 0.0761830062 -0.0302047655 -0.0887825564 -0.0696499199 -0.200082973
-0.176103309 -0.172745422 -0.10242673 0.0211031064 0.00918026548 0.0512584709 -0.0465750694 0.250306576
0.101470105 0.183640301 0.0507600978 0.374184489 0.13499485 0.135419995 -0.0348452516 -0.311427593
-0.420784503 -0.0365960523 -0.156495988 -0.120454289 -0.130951807 0.304087132 0.168381006 -0.00215353281
-0.0362082087 0.214038327 0.0116511611 0.269302785 0.0141541688 0.484439939 0.252018869 -0.0116054844
-0.170423642 0.210987166 0.085294947 0.192951158 0.089826189 0.416671664 0.248070076 0.356673002 0.178191215
0.502995849 0.168674856 0.467322379 0.188690364 0.61882627 0.161115527 -0.659276843 -0.42391175 -0.438010216
-0.364826947 -0.42657581 -0.260427177 -0.370129764 -0.128931507 -0.148063302 -0.0991805196 -0.233217418
-0.127240613 0.00944969244 0.150878593 -0.196568489 -0.0879704729 -0.261408746 -0.112029202 -0.11164254
-0.0347945169 -0.195655555 -0.0595012382 -0.147948623 -0.12546508 0.185398519 0.276408851 0.0752792433
0.101909555 0.176527634 0.262205184 -0.0410048775 -0.0198980905 -0.400532484 -0.274026036 -0.127173007
-0.0250851568 -0.171659276 -0.0831293687 0.0801467374 0.0977462754 0.0127597703 0.0402027257 0.203567103
0.139652044 0.15343456 0.19897972 0.295330822 0.233977079 0.0446226187 0.0797746554 0.273289114 0.179020852
0.0893494785 0.109363049 0.298891932 0.181427434 0.370035738 0.222286209 0.320660144 0.232782707 0.390081018
0.303052962 0.375591934 0.297358423 -0.435252368 -0.412445694 -0.398097903 -0.447632313 -0.23146449
-0.170196965 -0.25210914 -0.257304549 0.0340448096 -0.0490752831 -0.168306664 -0.202512428 0.118540458
0.0400254168 -0.17118527 -0.157697245 -0.0384580307 -0.0684869215 -0.115225844 -0.214713469 -0.00102533936
-0.0317961648 -0.140966505 -0.229318202 0.331450075 0.241872132 0.0731699988 -0.00409577554 0.281542927
0.127765939 -0.0792108625 -0.326460838 -0.245601341 -0.301269174 -0.0581870712 -0.171332538 -0.0438822582
-0.0561092943 0.0585674681 0.025031928 0.142332867 0.02114149 0.131540507 0.0483010709 0.254962236
0.0303360075 0.26660341 0.0897001475 0.128575683 -0.00986132491 0.260284305 0.010064289 0.185307071
-0.0247553959 0.252262712 0.0281238537 0.444403321 0.158693463 0.378118128 0.00604777876 0.363109291
0.116820768 0.288407832 0.0532511733 -0.776226342 -0.564688623 -0.28606087 -0.178432137 -0.53579849
-0.419359863 -0.158927768 -0.0538762175 -0.25996393 -0.211971343 -0.0133418068 0.0576227158 -0.222261876
-0.210903928 0.0590942837 -0.0312790051 -0.273446411 -0.244326696 0.0563230887 0.205557406 -0.319227397
-0.245567799 0.0202815291 0.102634326 0.108913988 0.0972346589 0.281407475 0.293921679 -0.0065358975
-0.0386752598 0.218948588 0.154751331 -0.303551048 -0.347992152 0.0893321186 -0.0168319158 -0.215818375
-0.148575649 0.182203904 -0.00388429803 0.161480889 0.0279876329 0.30977264 0.139041513 0.168116301
0.103076972 0.246339932 0.13786681 0.0407382622 0.00358988764 0.324310571 0.280267805 0.0885520205
-0.106847979 0.241015971 0.160286084 0.437207133 0.272401333 0.505608618 0.290333718 0.287161589 0.192802876
0.339908272 0.174779996 -0.509148717 -0.531709611 -0.235521793 -0.285380781 -0.410852104 -0.39893344
-0.165656924 -0.281688184 -0.121251263 -0.16791214 0.0129830632 -0.145855412 -0.0182255823 -0.226220876
-0.00733746076 -0.150954068 -0.178609177 -0.220733523 0.104963943 -0.00119889551 -0.193954691 -0.252906203
0.0473056957 -0.0683436245 0.191152066 0.0565782711 0.271331251 0.162265599 0.180422932 -0.104809813
0.0663061887 -0.0895913392 -0.0856585428 -0.346109152 0.0739722848 -0.197549418 -0.0102107553 -0.171652406
0.190851584 0.000184367585 0.268549919 -0.031951569 0.251324445 -0.125509918 0.28648901 -0.00351111195
0.347917855 -0.187049851 0.202829316 -0.0434380285 0.324560821 0.0625376701 0.26399979 0.00210417877
0.268600732 0.082039535 0.51224333 0.177723244 0.374419451 0.111683995 0.418077081 0.0440491587 0.272927374
-0.0731101334 -0.511550426 -0.404127955 -0.27142486 -0.111231118 -0.532852888 -0.412736714 -0.241793334
-0.199494913 -0.125597939 -0.0882242471 -0.0173836574 0.000121958132 -0.204912126 -0.225682646 -0.0919464082
-0.132219374 -0.129638851 -0.0602139942 0.098247245 0.0876555964 -0.3143242 -0.288585275 -0.104919642
-0.0714749694 0.185132831 0.176806524 0.328398228 0.198642924 0.0990372151 -0.0509237498 0.0896709412
-0.0109791048 -0.128379822 -0.216114029 0.0440411791 -0.0168161616 -0.0851037204 -0.228823572 -0.0297068432
-0.13649039 0.221118435 0.0652382076 0.199694395 0.0368908122 0.125118583 0.0927395225 0.0723716766
-0.0646750778 0.237979978 0.155768394 0.319269836 0.190281287 0.113787249 -0.0756594241 0.144904554
-0.118450522 0.522577405 0.233520404 0.350776315 0.206885517 0.250615209 0.0517896935 0.111632437 -0.114629708
-0.342109263 -0.435835928 -0.257054746 -0.348570168 -0.311260611 -0.438247949 -0.320431769 -0.37622875
0.0536138378 -0.0385073572 -0.0229084529 -0.15014039 0.00341755454 -0.204992175 -0.176680073 -0.422594905
0.025154002 -0.0767104626 0.0923775658 -0.0680611283 -0.125717103 -0.33133024 -0.11364428 -0.271058768
0.300899684 0.152791798 0.265598804 0.0779992044 0.0807060003 -0.105785571 -0.0712251663 -0.228946507
0.0461743064 -0.265751243 0.0629111454 -0.256971955 0.0801985115 -0.253513843 -0.0108969854 -0.155404076
0.272271514 0.0444410741 0.0983087867 -0.0781281739 0.113043696 -0.0713318959 0.0336820483 -0.180239469
0.23500523 0.0202138685 0.310959756 -0.134811461 0.277138025 -0.120019317 0.122816265 -0.204674408 0.503041208
0.215084046 0.288958669 0.0391823947 0.35651651 -0.036784742 0.0116406223 -0.318380475 -0.946794569
-0.691134512 -0.212826267 0.160557181 -0.591235816 -0.202657238 -0.291665733 0.00617587753 -0.119307689
0.0135211367 -0.109000869 0.216264606 -0.0392682888 0.218049884 0.0973929539 0.19222185 0.057583876
0.220880494 0.14683561 0.260494322 0.319802821 0.379379272 0.378857642 0.238762006 -0.745929956 -0.529035926
-0.436984718 -0.355722696 -0.36249578 -0.289608121 -0.26255402 -0.0769871101 -0.272633374 -0.194588304
-0.274482042 -0.15200676 -0.0417609327 0.0353872813 -0.0639209673 0.042575527 -0.331892282 -0.149841756
-0.0879750773 -0.155369714 -0.063271679 -0.0250351448 -0.0550791621 0.0259373561 0.175150394 0.225041434
0.109998964 0.183559313 0.222078651 0.162074789 0.204652458 0.0444732197 -0.294709355 -0.236757904
-0.0621794984 -0.17160821 -0.00298317103 -0.125153452 0.0784941763 0.166005626 0.116962932 0.0446461439
0.0845471919 -0.0120684942 0.244030535 0.145629182 0.226012871 0.170559376 0.134796053 0.039284654 0.124486431
0.0319715217 0.234151006 0.134278744 0.193267509 0.168811217 0.46314472 0.269016296 0.385127604 0.225900218
0.457772642 0.171837941 0.263662696 0.0819089711 -0.469278991 -0.428549707 -0.420877278 -0.321605325
-0.334296644 -0.206158131 -0.270513713 -0.15177013 -0.092648156 -0.00897101313 -0.258625418 -0.125793353
-0.0715416893 0.122717977 -0.185584351 -0.0856542513 -0.0801386535 -0.0361020677 -0.123905465 -0.0689345822
-0.0303223599 -0.0864937752 -0.156742722 -0.150279835 0.266409844 0.308520436 0.0798792914 -0.0418946519
0.188081712 0.201290131 -0.0863150805 -0.052569516 -0.139565647 -0.178963274 -0.154179648 -0.109311916
0.040345151 -0.0821656957 -0.0518675335 -0.158378571 0.212825164 0.174639508 0.0717024803 -0.0678833127
0.219716951 0.141919941 0.104369849 0.0573368073 0.20940645 0.191105649 0.189818442 -0.0533864982 0.214292958
0.0679511949 0.128667414 -0.0708705112 0.485440642 0.285196692 0.175994009 -0.00250679557 0.335025996
0.164771318 0.14873907 -0.0963544324 -0.350055993 -0.318083376 -0.329978943 -0.340386152 0.0165719371
-0.00997538492 -0.141359434 -0.172939137 -0.0108825238 -0.0281172302 -0.218347058 -0.264087588 0.297929555
0.135705352 0.18058458 -0.0140453875 0.055192966 -0.113780439 -0.0995086059 -0.197803766 0.470887721
0.300246388 0.0275149904 -0.334454536
    """,
    """
-2.34057045 -1.36835003 -0.261185527 0.670162737 -1.45688152 -0.9519642 -0.566442013 -0.251651645 -0.34479937
-0.104076006 0.472097933 0.800458968 -0.80268842 -0.0237403587 -0.451527119 0.0885133296 0.22508961
0.711775422 0.437419444 0.922777772 -0.258338898 0.212621272 0.651680768 0.955050945 -1.5558722 -2.00771546
-0.531854033 -0.94866991 -0.464223236 -0.907726526 0.616999984 0.0176831633 -1.0664711 -1.4135493
-0.00565365748 -0.513430059 0.0618663989 -0.498345882 0.972254157 0.433420062 -0.833115399 -1.04903388
-0.295405954 -0.645211756 0.175000608 -0.0452079698 0.648733914 0.314019054 -0.274987519 -0.515147328
0.116512209 -0.216653496 0.607596338 0.2822541 0.973645687 0.426380932 -0.87035042 -1.395926 0.383817345
-0.185456038 -0.194113851 -0.798155785 0.870654762 0.21541217 -0.33728525 -0.903400779 0.77983886 0.1286643
0.432877034 -0.315784663 1.25427091 0.586980343 -0.075742133 -0.386064917 0.579867423 0.185982972 0.271347612
-0.0686728582 0.894987106 0.334046543 0.280305564 -0.0833240226 0.760897994 0.285137296 0.784154654 0.28270483
1.10905242 0.750935078 -0.898521125 -1.23076344 -1.26020038 -1.58673394 0.319680601 -0.0262332782
-0.0779765844 -0.554705381 -0.395629704 -0.583152771 -0.706532419 -1.17093313 0.798636734 0.438181937
0.333728701 -0.15105845 -0.385325998 -0.607671022 -0.708024979 -1.03982866 0.646504819 0.371126205 0.2566576
-0.0673178509 0.175150588 -0.0834055096 -0.271939069 -0.613333046 1.13560808 0.833003521 0.592513859
0.184934527 -0.185702547 -0.531857252 -0.188601017 -0.710000694 0.451723874 -0.125995293 0.17057392
-0.37208271 0.318426907 -0.0987370387 0.0406006463 -0.447726399 0.974116743 0.454381526 0.500335276
-0.0577290803 0.321405262 -0.0582089573 0.218651533 -0.324346274 0.778599083 0.331100285 0.367863923
-0.0414335914 0.687492728 0.325702339 0.335435778 -0.0162230786 1.18304396 0.699582815 0.737850308 0.215108946
-0.344887733 -0.530306518 -0.7163921 -1.0272938 0.236783311 0.020887943 -0.107115828 -0.428934991 0.0757769421
-0.317062438 -0.357489616 -0.764326155 0.692654014 0.488306969 0.293811858 0.0367991067 0.42883265 0.143640146
-0.0395503342 -0.388406694 1.0029974 0.690917909 0.303644598 -0.195293859 -1.95079577 -1.02196884 -0.967879653
0.049304612 -1.42125773 -0.502753317 -0.368031532 0.534204125 -1.22678697 -0.979870617 -0.190623432
-0.0318350159 -0.305009097 -0.310523272 0.579886794 0.505780458 -1.14365947 -0.221516103 -0.607685983
0.216757685 -0.740737438 0.275477022 -0.24418591 0.645379305 -0.408378482 0.0306378901 -0.16791296 0.148381159
0.209805906 0.447161496 0.477703661 0.666902721 -1.39072311 -0.433575302 -0.125003487 0.676470697 -1.13550329
-0.257879645 -0.124510951 0.768085599 -0.552012205 -0.495500237 0.518266201 0.477251112 0.0398443229
-0.0550853312 0.801449358 0.664677858 -0.599206805 0.3484402 0.125868142 0.818067193 -0.524324894 0.348497152
0.0122808749 0.791119576 -0.00826827902 0.326219141 0.427428901 0.658200264 0.321543813 0.365199357
0.681472778 0.65726465 -1.38284409 -1.78474307 -0.169574708 -0.545403361 -0.568513393 -1.18955839 0.431225717
0.00986093655 -0.759741068 -1.28683138 0.272351742 -0.236935124 -0.0242553987 -0.677549958 0.960368633
0.326626331 -0.560992539 -0.712845623 -0.0828155205 -0.267991483 0.021231059 -0.227156505 0.425253689
0.0873462185 -0.0595597066 -0.2228273 0.324531287 -0.148436844 0.504672348 0.116407789 0.902204037 0.268791914
-0.617358267 -1.12778485 0.582620919 0.0273583718 -0.279965043 -0.916549265 0.784196556 0.172047123
-0.149760902 -0.721585751 0.939093709 0.272655457 0.2208547 -0.397844017 1.18040919 0.449722946 -0.0222776514
-0.260332823 0.727484345 0.192636937 0.250188053 -0.16754654 0.778981149 0.241974518 0.440963477 -0.030698033
0.912852883 0.334114343 0.621515572 0.128256053 1.11124444 0.451133311 -1.29874647 -0.0855639726 -1.63364363
-0.538479388 -0.577726126 0.345985621 -1.05965412 -0.0678709 -0.42927748 -0.123050906 -0.991414368 -0.65592736
0.374162853 0.618078411 -0.0975842923 -0.0290782582 -0.718657553 0.206624493 -1.0123632 -0.0982769281
-0.145908758 0.732134521 -0.608888566 0.263108402 -0.0229058228 0.407218128 -0.574439049 -0.142315015
0.747395456 0.88335681 0.107008748 0.246195287 -0.623291373 0.298705161 -0.841882348 0.117720187 -0.380986691
0.47326383 -0.72059679 0.182608977 0.149579436 0.301872104 -0.21369341 -0.086174868 0.654058456 0.690991938
0.161010027 0.196643591 -0.0939920545 0.758088052 -0.299114525 0.450756907 0.0672115684 0.795466423
-0.327684373 0.439525187 0.444761038 0.67462033 0.0906108171 0.280505806 0.795456886 0.892423034 0.250373363
0.466935039 -0.727381229 -0.90570581 -0.935778975 -1.28738475 0.0357057825 -0.228278726 -0.17726855
-0.61655134 -0.0710776672 -0.468761355 -0.455126345 -0.88633877 0.673057079 0.236178726 0.261823922
-0.443350434 -0.146875709 -0.440778911 -0.375689983 -0.7403813 0.500973344 0.127312332 0.0888336748
-0.225132257 0.368646801 -0.0513347574 -0.0305953734 -0.469464272 0.92917335 0.551992774 0.481942892
-0.0123610469 -0.000391016423 -0.438728333 -0.192747906 -0.652682543 0.348108917 -0.179596946 0.137645125
-0.408939689 0.457507372 -0.0982632115 0.186132208 -0.415418476 0.884176433 0.301868081 0.498132914
-0.190925434 0.367826492 0.00719269225 0.304615796 -0.197679386 0.601292491 0.24787429 0.381148726
-0.102841012 0.770477116 0.308402449 0.542548835 -0.0656946227 1.00065494 0.511970758 0.677387059
0.00387948845 -1.47806668 -0.353616685 -0.289647549 0.712770522 -2.10559297 -0.904448032 -0.82121408
0.0784694776 -0.680747986 -0.308891922 0.326018184 0.600331843 -0.878621876 -0.744573832 0.14650099
0.070120275 -0.692282856 0.474387169 0.0298959631 0.97428906 -1.38265073 -0.18880105 -0.812554061 0.217013225
0.0898212194 0.518504858 0.538951755 0.818991303 -0.330505013 -0.0182763282 0.0298707001 0.246228024
-0.850364327 0.0373458378 0.113964424 1.15766096 -1.45791507 -0.53864491 -0.461903721 0.376316428 -0.110235602
0.124297865 0.819671273 0.886759162 -0.353614479 -0.479320586 0.456004083 0.321592301 -0.177858084 0.817623973
0.512275815 1.30960858 -0.915805459 -0.000191219428 -0.309748501 0.461391747 0.41578877 0.760146916
0.883551061 1.03713191 -0.0504900701 0.10758359 0.38915211 0.473577917 -0.777760625 -1.11685812 0.422128499
0.0173894167 -1.22652042 -1.57013392 -0.116415143 -0.533940077 -0.255121529 -0.717660725 0.793748975
0.287649184 -0.644257963 -1.06978858 0.360705137 -0.158272341 -0.106141806 -0.129277468 0.53538233 0.281110525
-0.642635345 -0.71410352 -0.0866080821 -0.411938131 0.352935255 0.215662897 0.803695917 0.475046694
-0.0688906088 -0.400022596 0.335303128 -0.100050494 -0.217288345 -0.710981429 0.892072618 0.433961034
-0.682873666 -1.18855023 0.430846125 -0.212399617 0.21312815 -0.275878459 1.19212735 0.60236001 -0.0838271976
-0.683806956 0.745726049 0.136514202 0.393546909 0.121335119 1.04878163 0.58595556 -0.1878234 -0.510598481
0.37848255 -0.0379481278 0.805422127 0.330692947 1.21829188 0.694831491 0.206941858 -0.225696713 0.738374472
0.00749267824 -0.876796007 0.372797847 -1.01242745 0.0470429771 -1.20569885 -0.0522869192 -1.53013813
-0.513737381 0.0286656674 0.347366542 -0.353722423 -0.0995279774 -0.236658931 0.131212369 -0.640624046
-0.445553243 -0.215433717 0.851916492 -0.482742935 0.473931253 -0.776291132 0.305625588 -1.1446557
-0.215534359 0.461838037 0.855615377 0.0446039513 0.412224382 0.103263222 0.347434819 -0.357713193
-0.174069658 -0.279317319 0.777408779 -0.483601213 0.496701896 -0.814446509 0.178478628 -1.08833241
-0.153874844 0.473532796 0.669981241 0.129701599 0.232650936 0.207556337 0.307605833 -0.221421897 -0.163487524
0.208873764 1.12343168 0.00625277823 0.80485183 -0.404205531 0.515836477 -0.644786179 0.121983618 0.739779294
1.00554824 0.435912251 0.619516671 0.371485859 0.579739749 -0.10166461 0.00807595067 -0.211873382 -0.279219061
-0.467135459 -0.675618649 -0.525740385 -0.741409957 -0.785342872 -1.09561825 0.293550044 0.0386992842
-0.0150748864 -0.411799431 0.038515456 -0.437243104 -0.349972188 -0.885044754 0.176609784 0.11895597
0.00060298288 -0.21791631 -0.193589017 -0.403973103 -0.45666182 -0.77236706 0.718688369 0.474196345
0.405270129 0.0286700614 0.327205658 0.00754759647 -0.0582664348 -0.557141662 0.221628025 -0.0253474284
0.0992829129 -0.252017677 -0.101468042 -0.496152133 -0.300860167 -0.930271506 0.689241469 0.294822484
0.471957415 -0.108469345 0.510871947 -0.055532869 0.0348469317 -0.493321925 0.691610098 0.378369719
0.547562063 0.177837104 0.216082498 -0.157224908 -0.0777045563 -0.503465235 0.998980045 0.602641761
0.720073283 0.278256476 0.631717384 0.134859756 0.272620618 -0.310888469 -1.6183027 -1.26135027 -0.616417289
-0.193837792 -1.05258596 -0.583732486 -0.0392246321 0.358174652 -1.02135456 -1.04766047 -0.0448281206
-0.0634051785 -0.132642806 -0.313207924 0.722808182 0.491331786 -0.878660381 -0.137248099 -0.637042344
-0.0122226076 -0.362343192 0.322972476 -0.141058475 0.369878978 -0.239344805 0.0904104784 -0.137401104
0.0791443586 0.339175642 0.484135389 0.433550119 0.487065762 -1.00118291 -0.660884678 0.00847430341
0.424267024 -0.739393115 -0.366708368 0.263965189 0.463214457 -0.444685429 -0.46738413 0.506890237 0.327540457
0.155215889 -0.101136424 0.851679504 0.700301766 -0.281403899 0.257567137 0.22608158 0.521119177 -0.169626251
0.27147603 0.209950984 0.515699148 0.195018828 0.271016359 0.437252104 0.404040843 0.485415846 0.41893211
0.5782969 0.61075896 -1.27055395 -1.79951477 -0.0530974418 -0.656646311 -0.487892807 -1.09622633 0.653085411
-0.05610824 -0.727258623 -1.3400116 0.414788395 -0.33861199 0.133587807 -0.64953351 1.09078562 0.278698832
-0.435551465 -0.673712552 -0.0546392873 -0.476964414 0.147991568 -0.124920033 0.426438421 0.00670046825
0.153197512 -0.304008871 0.34710899 -0.273010582 0.705967844 0.16534318 0.79278481 0.217591867 -0.549121857
-1.26627433 0.613329113 -0.0338199362 -0.150856256 -0.814465046 0.938723564 0.156899959 -0.119252145
-0.890188158 0.933706701 0.0750752836 0.374577641 -0.458269924 1.247962 0.368259639 0.145151034 -0.278686136
0.665095747 0.0619857199 0.399895251 -0.0832683891 0.701211751 0.122922704 0.547906041 -0.0813332945
0.814752817 -0.00218986254 0.670178235 0.216885224 0.966772437 0.244558841 -1.15900183 -0.424047142
-1.32174969 -0.790139675 -0.231763378 0.237001657 -0.719406605 -0.222844109 -0.352572083 -0.175469443
-0.733659506 -0.721932173 0.497085035 0.506687641 -0.02182208 -0.127180517 -0.497923106 -0.00844698679
-0.899235964 -0.348772198 0.0944724381 0.683834732 -0.359131604 0.0409882516 0.113360994 0.290193141
-0.473759681 -0.28370738 0.777241349 0.889559448 0.161320314 0.0971026272 -0.438095719 0.0453403518
-0.602629781 -0.0940875262 -0.0818188787 0.32078886 -0.392477363 -0.0659349412 0.137923881 0.142256528
-0.0789520144 -0.167980075 0.719275415 0.569443107 0.279271603 0.0965395942 0.0956036523 0.534432113
-0.171056524 0.125265017 0.335675001 0.679033279 -0.107842013 0.173375085 0.596116483 0.664422691 0.0637970716
-0.00620989455 0.836357236 0.931079566 0.362892538 0.290032476 -0.547056913 -1.00070786 -0.843732893
-1.34512806 0.156207696 -0.325964153 -0.0755059719 -0.649371028 0.00795174483 -0.595482111 -0.428443849
-0.979119956 0.763353229 0.148662359 0.302853584 -0.477031887 -0.12045034 -0.509730518 -0.388392597
-0.792266071 0.564892471 0.169129521 0.123028047 -0.298447758 0.378563136 -0.043015033 -0.0478084646
-0.656097651 1.06563342 0.443225265 0.510566592 -0.18714501 -0.0121739469 -0.516705275 -0.0374417119
-0.724311888 0.458185911 -0.285650313 0.211620674 -0.466056556 0.505035818 -0.160697669 0.273271114
-0.441471606 0.94506377 0.154801369 0.552135289 -0.259316295 0.451949209 0.00575897424 0.264052778
-0.331047386 0.722025514 0.152264729 0.401842982 -0.242048919 0.829294682 0.175304353 0.427550644 -0.246597305
1.09387565 0.367284119 0.710001588 -0.183223799 -1.19731176 -0.620024979 -0.00733531779 0.49944827 -1.60455072
-1.08423579 -0.563192964 -0.102309905 -0.506148458 -0.35706082 0.485178232 0.503872871 -0.693200469
-0.796877444 0.171354741 0.0658440515 -0.356666297 0.352822572 -0.0103595844 0.624632299 -0.937623918
-0.238191098 -0.618733943 -0.081178695 0.202397197 0.554872692 0.409537762 0.676161706 -0.209200501
0.0176611282 -0.0148567585 0.046894934 -0.54456526 -0.11628101 0.383529544 0.840459347 -1.07062769 -0.70013237
-0.20078966 0.160984114 -0.0204287004 -0.0783070549 0.848944068 0.755696893 -0.25261718 -0.414355576
0.541855931 0.253724962 0.0558321252 0.701999605 0.438687831 0.917248428 -0.619273484 -0.0175996963
-0.197579399 0.182183608 0.512681067 0.634516835 0.764452994 0.768756509 0.0787383616 0.14090611 0.218614087
0.367268831 -0.817778051 -1.12425566 0.387962371 -0.0565589927 -1.08162308 -1.50928414 0.110335067
-0.449286222 -0.154747039 -0.742419899 0.870573163 0.216761649 -0.499879241 -1.17028737 0.428517818
-0.254594833 -0.0155603057 -0.107888132 0.411627173 0.172469765 -0.397960454 -0.65586704 -0.0964805186
-0.517467022 0.520285368 0.206338868 0.730533719 0.248923481 0.091906324 -0.448695302 0.229179353 -0.267734796
-0.114676498 -0.758427322 0.897130966 0.288829952 -0.521168172 -1.20788097 0.41518119 -0.251467109 0.258562535
-0.448580652 1.15255117 0.442949593 0.0507168621 -0.756948471 0.859161019 -0.0448762849 0.428407013
0.118622087 0.903973103 0.442473978 -0.0148536768 -0.492780715 0.303450286 -0.253892273 0.832651019
0.280654639 1.12223423 0.468731254 0.336377323 -0.137643814 0.613608956 -0.123987988 -0.612223446 0.145368665
-0.815544128 -0.166555122 -0.848395526 -0.297839642 -1.22691858 -0.742555618 0.0920435935 0.312930495
-0.297053188 -0.236365959 -0.116346575 0.0517893694 -0.531457722 -0.642711043 -0.0283847451 0.60908401
-0.375305891 0.234193921 -0.514944434 0.18093507 -0.977576673 -0.390783876 0.543998063 0.751900494 0.035266757
0.225517914 0.259238482 0.394658715 -0.335899532 -0.333769679 -0.0356686413 0.539438903 -0.285301536
0.195542783 -0.512053072 -0.0229438655 -0.801468253 -0.425604939 0.483712345 0.475154757 0.139836356
0.126141861 0.281460583 0.190804482 -0.225738198 -0.224773318 0.398319393 0.898441553 0.0381327458 0.478704333
-0.106209785 0.350097716 -0.532653928 -0.103716739 0.831829607 0.915532291 0.362747252 0.537577689 0.42150417
0.449809551 -0.0950560272 -0.160767853 -0.260258913 -0.472821206 -0.308528334 -0.732940555 -0.395957828
-0.788931012 -0.661702454 -1.20380867 0.402652979 -0.120189026 0.0277058519 -0.562825084 0.0707596689
-0.475373864 -0.32939589 -0.960113883 0.248750791 -0.0150272902 0.106153511 -0.342395216 -0.0724346414
-0.468283683 -0.495155543 -0.894858778 0.723458648 0.385676324 0.339185417 -0.095754087 0.418972552
-0.0396805443 -0.089929238 -0.617842972 0.22765772 -0.171446338 0.125420183 -0.385092407 0.0257283188
-0.531721294 -0.259833634 -0.902315259 0.697337866 0.166403949 0.513414562 -0.174723297 0.500665665
-0.22588478 0.0810839161 -0.582506835 0.756662548 0.317509681 0.408661515 0.00957911555 0.335004956
-0.139231443 -0.0305118188 -0.605562091 1.08479202 0.561244428 0.638046443 0.0797533691 0.682336092
0.0890583396 0.231987223 -0.278440773 -1.54573762 -0.785300612 -0.299507976 0.138653845 -0.750335991
-0.619694173 -0.300538778 -0.230680272 -0.0224438012 -0.035811916 0.35180968 0.241552263 -0.108451441
0.185252845 -0.163190231 -0.101861946 0.467169672 0.495705515 0.358770013 0.381762922 0.281480044 0.389796019
0.328216851 0.290784866 -0.893176079 -1.41106403 -0.269494206 -0.777138948 -0.242623612 -0.819515109
0.309755862 -0.292438805 -0.360206008 -0.994370103 0.160205141 -0.533590913 0.156835571 -0.425600201
0.713661432 -0.0253484696 -0.297341228 -0.556705415 -0.149273723 -0.506720603 0.209372044 -0.149809912
0.3004978 -0.157851651 0.171964541 -0.160492346 0.226804078 -0.311261982 0.58935976 0.142564252 0.635116041
0.0252654515 -0.299336791 -0.86563462 0.443601906 -0.147045165 -0.0364921503 -0.702112615 0.553812444
-0.163824856 0.134520844 -0.577909827 0.80708015 -0.0624818802 0.345866293 -0.433411181 0.87312156
0.0627655461 0.275959015 -0.0856748745 0.595968604 0.100683279 0.311037779 -0.191454917 0.466825366
-0.0746321008 0.589997828 0.100018792 0.632699966 0.0070286789 0.712507367 -0.00726165622 0.741252422
0.117446631 -0.517250955 -0.867060959 -0.926219642 -1.23419118 0.183814421 -0.215548873 -0.187779143
-0.797905087 0.073140271 -0.437157273 -0.443504155 -1.03431129 0.655693293 0.0515385047 0.221834794
-0.500384629 0.0335341208 -0.396178842 -0.47342056 -0.958044112 0.541610122 0.157224655 -0.0507660769
-0.44323954 0.374118358 0.0419870652 -0.234599039 -0.685567498 1.00199461 0.490764499 0.289440304 -0.289383888
0.0956183821 -0.38507095 -0.103063986 -0.642918766 0.395279527 -0.264759004 0.133528218 -0.608819902
0.511619449 -0.097881183 0.215550318 -0.480382085 0.757418513 0.0998646691 0.333792299 -0.378004879
0.553055644 0.0601939745 0.170541972 -0.386978328 0.564651489 0.0709892437 0.168833375 -0.430803299
0.908516943 0.247768313 0.352665812 -0.305262536 0.963469028 0.300903618 0.476587445 -0.140399814 -0.171060368
-0.464461356 -0.680153966 -1.01873171 0.249206707 -0.0607582517 -0.0775127038 -0.581527293 0.109593146
-0.463702083 -0.389891446 -0.936654449 0.69361639 0.44770202 0.255659491 -0.209136844 0.416689813 -0.189726725
-0.167367682 -0.699227273 0.985780358 0.552143097 0.0604631677 -0.233114779
    """,
    """
-0.925720811 -0.312152445 0.128640115 0.445227236 -0.687490344 -0.465951592 -0.279610991 -0.0838426054
-0.00523325987 -0.0342519954 0.318681806 0.365298182 -0.350677878 -0.237273857 -0.514590681 -0.26291582
0.305693239 0.401821822 0.228672862 0.214629784 -0.169579029 -0.0717616081 -0.0343241245 0.0541958027
-0.620435834 -0.507630825 0.103041939 0.0582958311 -0.0982653201 -0.0949855074 0.409816325 0.364160955
-0.197607845 -0.920529664 0.420045823 -0.437903553 0.473689437 -0.472846389 0.952069938 0.012410434
-0.364655316 -0.177701339 -0.221979648 -0.14761506 -0.0342623293 0.290284842 0.109215826 0.247632995
0.0131016765 -0.651611328 -0.0149388956 -0.749829113 0.607301235 -0.0895882547 0.591192901 -0.177404687
-0.519250095 -0.344651878 0.293378532 0.377163798 -0.389477313 -0.226863429 0.290657938 0.30660674
-0.119684197 -0.94191879 0.65977335 -0.16954723 0.192521423 -0.704280555 0.78578192 -0.134106904 -0.265498877
0.100074895 0.0939547941 0.194155172 -0.377639174 0.0799974501 -0.08845485 0.145313874 0.0790613815
-0.49010703 0.24517332 -0.424191207 0.250343531 -0.456909567 0.364478379 -0.336644262 -0.231322363 -0.42628482
0.0107049365 -0.155076995 0.298223138 0.268209815 0.411305904 0.245427117 -0.131799832 -0.933040142
0.240786076 -0.52878046 0.660530627 -0.128648341 0.816784024 0.0132069951 0.169911131 0.205917701 -0.618222713
-0.56771034 0.601385415 0.661292195 -0.134313837 -0.171383351 0.33510828 -0.323284835 -0.437530041 -1.06663132
0.979898632 0.258872718 0.226856709 -0.500169992 -0.220728889 -0.302008837 0.144612759 0.152220234
0.0259354636 -0.0627792627 0.124248967 0.129395366 -0.0692637265 -0.80234164 0.481379241 -0.256835103
0.383098841 -0.426955849 0.663353205 -0.167055726 0.230862394 0.329482853 -0.389115721 -0.292962313 0.2149169
0.351786375 -0.472393036 -0.328162551 0.29027313 -0.23439531 -0.110572062 -0.850194275 0.66119343 -0.108291343
0.000717277289 -0.708743453 0.0702078566 0.107088007 0.0136857666 0.127910435 0.280823946 -0.444276035
0.384538114 -0.351405144 0.493544966 -0.337595344 0.523556471 -0.278455824 0.455575705 -0.140532628
-0.299196482 -0.865889728 0.687707186 0.0539298728 -0.0108997747 -0.668039143 0.543301225 0.0919377208
-0.488588452 -1.13275909 -0.870910943 -0.383519828 -0.235492945 0.269077152 -0.29535377 0.0197418425
-0.0145866219 0.496943951 -0.57483983 -0.45472008 -0.0565199591 0.0194940493 -0.0946369544 -0.162425071
0.389885753 0.297239751 -0.67359966 0.0878525153 -0.441877186 0.0615716353 -0.310834318 0.316941559
-0.100184001 0.408395678 -0.401941448 -0.165840268 -0.376879185 -0.159465462 0.242428079 0.264784068
0.213138223 0.20622009 -0.592907429 -0.159972653 0.241649657 0.448089927 -0.66083771 -0.228366256
-0.0448824465 0.253186524 -0.265097499 -0.505714417 0.463357151 0.216489062 -0.152905926 -0.536774278
0.455682844 0.0843795538 -0.380190015 0.27650097 -0.0294081867 0.498053998 -0.608438849 0.117568158
-0.301451534 0.238168791 -0.098774381 -0.0666736662 0.131593123 0.015719017 -0.0141795231 -0.20917052
0.0498201922 -0.0553688519 -0.541051686 -0.258749008 0.149715945 0.211015031 -0.298403531 -0.175211012
0.250621259 0.392288804 -0.0531140305 -0.92123282 0.55400759 -0.250332862 0.319627315 -0.569848776 0.873705745
-0.0383877754 -0.353925645 -0.0111237001 -0.0872974768 0.0422989018 -0.173742443 0.184648558 0.060092099
0.160749301 0.0251085702 -0.533688843 0.157341242 -0.53398937 0.458905756 -0.250955939 0.510674775
-0.241847411 -0.494969606 -0.14654541 0.420769572 0.560358763 -0.624934554 -0.248397961 0.164492652
0.290678322 0.0846609324 -0.867862105 0.822240472 -0.0332388356 0.0909992158 -0.821789801 0.749083817
-0.129230902 -0.326153398 0.219318449 0.205762222 0.295194983 -0.491281718 -0.0316073783 -0.0859318003
0.188388035 0.195012376 -0.562321305 0.400859654 -0.322834522 0.188123256 -0.528570592 0.32634452 -0.407604754
-0.54511714 -0.000995606766 -0.353790671 0.0352270007 0.0236947145 0.293593347 -0.0764528662 0.388405532
-0.403086543 -0.299955577 -0.180402204 -0.0294692889 0.232780904 0.150904894 0.311210006 0.228222013
-0.129194722 0.491445005 -0.90353924 -0.325931817 0.333388954 0.880791128 -0.442050815 0.0138362255
-0.108093232 0.216006666 -0.792424858 -0.529201508 0.578113377 0.666233957 -0.155355945 -0.132254764
-0.291735619 0.014017337 0.0262284018 0.321570009 -0.181440383 0.0642738193 -0.17772533 0.125134215
-0.185046807 -0.315985918 0.280126721 0.0721374229 0.0626655445 -0.194831148 0.336669028 0.115448028
0.0728200674 0.60724318 -0.527292371 -0.0454036221 -0.0613935664 0.453953922 -0.674112678 -0.200542703
0.184970543 0.192654952 -0.336053669 -0.404563218 0.315123409 0.179236054 -0.353348941 -0.429147571
-0.213297129 -0.210862115 0.0339017175 0.00135416689 0.152984023 0.0685198531 0.295943707 0.157178298
0.0138743734 -0.799270272 0.372085124 -0.39464286 0.561224043 -0.319416136 0.778154612 -0.0836324766
0.213861331 0.24531211 -0.511339188 -0.459533095 0.461504221 0.544630229 -0.26292178 -0.252882391 0.326278299
-0.221679047 -0.23400037 -0.957263291 0.819753051 0.124992058 0.190128848 -0.470313609 -0.132023618
-0.11177671 0.26296857 0.290029258 -0.130897745 -0.169573128 0.122563705 0.0196430888 0.116772979 -0.82425487
0.616436541 -0.240674242 0.340935588 -0.616075754 0.577355444 -0.2433604 0.206663117 0.384957433 -0.299736023
-0.190921217 -0.0131640304 0.259671837 -0.379707605 -0.296631366 0.406489074 -0.242377132 -0.0681174472
-0.769958198 0.511435747 -0.227926612 -0.102147713 -0.796778381 -0.519654989 0.130525172 0.0178199653
0.51661998 -0.586884916 0.00200868933 -0.131806403 0.448560297 -0.436001509 -0.173925146 0.127283782
0.267041832 -0.137718394 -0.258552372 0.316003859 0.132993132 -0.568680584 0.295106888 -0.379504085
0.399498969 -0.366905242 0.288439184 -0.14044705 0.321981698 -0.268264711 0.0410177708 -0.212834075
0.113981597 0.0468306877 0.0580846816 0.0463920794 0.126778096 -0.18740651 0.41411373 0.516387165 1.0086621
-1.02583981 -0.395354956 -0.40964815 0.063286677 0.0656832606 -0.100042619 0.747863293 0.560392737
-0.621969104 -0.852522969 0.0554720052 -0.238554031 -0.0253669526 0.681614518 0.270345718 0.813808262
-0.996742129 -0.253634453 -0.628589034 -0.0282811187 0.113106847 0.218053669 0.342814267 0.300437093
-0.491650015 -0.582113802 -0.306214541 -0.368112475 -0.201966286 0.105926074 0.412527263 0.559675634
-0.553740323 -0.277387083 0.114429481 0.260776103 0.159186184 -0.508658886 0.786171556 0.0480872467
0.0587167665 -0.716671348 0.621438861 -0.261865914 -0.259244561 0.287132621 0.0905510113 0.406221211
-0.488396108 0.0324434713 -0.0953853726 0.102822162 0.251405895 -0.320144713 0.364804864 -0.328680634
0.147788435 -0.478853077 0.2546691 -0.331633061 -0.155929312 0.228656888 0.722698927 0.934412241 -1.10150075
-0.528066933 -0.169943601 0.14571698 0.272047371 -0.467116684 1.07881343 0.239542529 -0.40576458 -1.09065807
0.299843937 -0.427249163 -0.0559242293 0.532302201 0.47577545 0.775153816 -0.902653039 -0.326350152
-0.42626676 -0.177891925 0.197371051 -0.18499212 0.614381492 0.0543823205 -0.307549268 -0.880451322
-0.0623915642 -0.724554777 -0.234231547 0.336857289 -0.347312212 0.276904732 -0.0767211094 0.290567279
-0.133663177 0.336399704 -0.193877369 -0.0469104983 -0.227016523 0.0445324704 0.031854108 0.0307396073
0.0978556648 0.0555850454 -0.085825853 0.749481678 -0.837842643 -0.0529175811 0.220293298 0.753545225
-0.669249415 0.0526658483 0.00239667878 0.359102964 -0.712675571 -0.326272309 0.376333535 0.540431321
-0.338625401 -0.188278213 0.145562857 0.571083665 0.279853553 0.628003061 -0.553475499 -0.187937438
-0.633296907 -0.213495895 0.187392488 0.0740997195 0.427821368 0.306812465 -0.365259111 -0.580863953
-0.264280438 -0.310237825 0.341646522 0.986062527 -0.227544188 0.267025352 -0.449935943 0.144043833
-1.02717006 -0.474626809 0.373618841 0.460389465 -0.104831263 -0.166285962 -0.186109364 -0.224319756
-0.725697279 -0.800156713 0.0915419832 0.228803262 0.163689479 0.210334778 -0.101288565 -0.0334839225
0.00205567712 0.0055628675 0.277452826 -0.404123068 0.460331529 -0.233213574 0.292735726 -0.478974074
0.43483451 -0.302760065 0.208047986 0.491240412 -0.353335619 -0.119071372 0.132589027 0.374267429 -0.456249356
-0.270424396 0.350037366 -0.0811069459 -0.136582494 -0.695886552 0.513255477 -0.0433503762 -0.122889929
-0.725362301 0.165525079 0.308235586 0.438716859 0.558186531 -0.520496726 -0.408900738 -0.340750426
-0.241366148 0.375983387 -0.414823502 0.714104474 -0.022012338 -0.195902213 -0.917324722 0.0959299728
-0.750768125 0.377950013 0.658225715 -0.144983053 0.118441202 -0.387932926 -0.0314972438 -0.905099273
-0.654576778 0.47470367 -0.0311521068 0.195160389 -0.504594326 -0.0995873064 -0.636703253 -0.48487395
-0.993023813 -0.718364835 -0.395564854 -0.0964841396 0.166008964 -0.299552053 0.0523993894 0.194119841
0.463231921 -0.471841753 -0.492225081 0.0352705717 -0.0490278676 0.175837904 -0.177752882 0.483478397
0.244262069 -0.555884838 0.0361430831 -0.396605521 0.0415781178 -0.18404007 0.362260103 0.0448720977
0.367104679 -0.142270476 -0.0860175788 -0.323652148 -0.354031175 0.390172601 0.338388205 0.212340578
0.0872942805 -0.64272213 -0.239258006 0.246996626 0.415431291 -0.55534631 -0.218560159 0.0953153893
0.372413874 -0.19976607 -0.481110215 0.492445201 0.199659154 -0.0347154811 -0.45649761 0.547197819 0.135540649
-0.312964588 0.241429046 -0.00659912452 0.349853992 -0.467280179 0.0555751398 -0.141566515 0.200165585
0.0137189571 -0.134007946 0.0229281597 -0.213470027 0.113770701 -0.10218107 0.01781087 -0.190898255
-0.572892487 -0.394006819 0.167940021 0.193674803 -0.32476145 -0.113202952 0.467111707 0.473035097
-0.120506927 -0.949789584 0.538493276 -0.278263539 0.45134905 -0.565086246 0.914137602 -0.00147987937
-0.399553299 -0.105612449 -0.0532732233 -0.0359446034 -0.0947044492 0.168049484 0.176680997 0.213019341
0.137481809 -0.514730275 0.0659142211 -0.64308244 0.558198929 -0.120246179 0.494803816 -0.218761966
-0.562997103 -0.196716592 0.457003236 0.432872802 -0.468760133 -0.256720692 0.313673824 0.363964766
0.0263404716 -0.884227812 0.741392016 -0.078734532 0.126948372 -0.771062374 0.800087333 -0.107482128
-0.316338003 0.089489378 0.182025477 0.229716763 -0.408815414 -0.0345502719 0.0668781847 0.164516658
0.216558293 -0.567769945 0.311462373 -0.455359578 0.288144141 -0.443218708 0.317640036 -0.382246375
-0.50811249 -0.102097459 -0.259891778 -0.0731990412 0.0805453658 0.197600558 0.147499412 0.337022185
-0.292435795 -0.515915871 -0.0420288183 -0.2025958 0.40641588 0.0485516153 0.526253879 0.268061876
-0.126694024 0.376939982 -0.766271591 -0.391596735 0.437479168 0.845410824 -0.32419017 -0.107443847
0.0839802623 0.0901681483 -0.7584005 -0.687785685 0.74470067 0.71426779 -0.048168581 -0.202824995 -0.310943753
-0.115134165 0.171194434 0.234226912 -0.163677201 -0.0318611227 0.0722368956 0.129419729 -0.0933452025
-0.508683205 0.282307625 -0.000856684521 0.107950866 -0.250761956 0.404626369 0.0798516348 0.115990035
0.457083732 -0.403662831 -0.145510063 0.0646501184 0.381574094 -0.486000657 -0.27543509 0.250341713
0.171941698 -0.351991028 -0.520278931 0.366375059 0.154562503 -0.313695103 -0.439146847 -0.20968473
-0.472853631 0.142301425 -0.0724358633 0.312845021 -0.047443673 0.490907848 0.214462385 -0.0720379204
-0.911709011 0.366958439 -0.388759166 0.479943365 -0.341382295 0.889630616 0.0775528699 0.150623843
0.0639931783 -0.406805456 -0.581687748 0.548022091 0.412526786 -0.0196301322 -0.197395071 0.290462434
-0.266843617 -0.272944421 -1.00069177 0.862733841 0.141288191 0.1637564 -0.530792356 -0.122545063 -0.417880744
0.363536119 0.140052393 -0.086332567 -0.257150948 0.328323722 0.103501931 0.0955116227 -0.835406661
0.596436977 -0.247706071 0.326363176 -0.67378974 0.714343667 -0.183170155 0.186749876 0.160405695 -0.167979881
-0.393354356 0.127164528 0.139900267 -0.214840218 -0.281165838 0.303736895 -0.344453484 -0.104899079
-0.773308456 0.498523802 -0.162417561 -0.0926983282 -0.714440405 -0.530175865 0.115118578 0.024094969
0.527950406 -0.52436626 -0.0919615999 0.136481866 0.338795722 -0.290487528 -0.248990178 0.210089564
0.139260232 -0.0946938768 -0.246023938 0.333494991 0.120058797 -0.450497985 0.323814422 -0.192250967
0.259950548 -0.304870576 0.27031064 -0.122515529 0.213501081 -0.126360849 0.1021249 -0.231235221 -0.112048015
0.156944245 0.13017489 0.0930141285 -0.00786348712 -0.0689785555 0.267353684 0.592469513 0.938387156
-0.953957021 -0.460665554 -0.274380594 0.0579705238 0.0285343397 -0.170359671 0.71493566 0.481542319
-0.436127007 -0.706932485 0.0946234316 -0.258618563 -0.0904953778 0.554035008 0.312194407 0.676990926
-0.821547329 -0.198544845 -0.441523671 -0.0987845957 0.223407462 0.21916236 0.334076285 0.209880605
-0.348279744 -0.560091972 -0.334333092 -0.474632323 -0.291126788 -0.0522483177 0.481069922 0.504739344
-0.472653508 -0.242562935 0.233715013 0.296751827 0.164106548 -0.603155553 0.681270719 -0.0505007766
0.095079042 -0.721965313 0.585386753 -0.229175255 -0.185357079 0.153698042 0.0918254927 0.268247694
-0.44300288 -0.0486050434 -0.0848210752 0.0296098739 0.232940063 -0.278905034 0.198417783 -0.397094935
0.254335225 -0.448783576 0.240281329 -0.421514541 -0.180224657 0.132033333 0.777858853 0.765311062
-0.955785394 -0.540227473 -0.0205214191 0.0944574103 0.32607466 -0.498913318 1.05129731 0.237442508
-0.297087401 -1.09396482 0.305246413 -0.415071338 -0.118396796 0.374949992 0.4338772 0.655255377 -0.817748487
-0.308603466 -0.307381541 -0.154064104 0.345434874 -0.242429495 0.58255887 -0.148254767 -0.211612627
-0.859662235 -0.114390574 -0.6319381 -0.240087613 0.227182046 -0.139499724 0.190040335 -0.0646867305
0.201758832 0.00929703005 0.213501915 -0.112892702 -0.199592859 -0.0233751386 -0.103871904 0.143926308
-0.0313536115 0.205442071 0.0130009018 0.00100605283 0.578557789 -0.730661571 -0.107898585 0.243145213
0.632210195 -0.448630899 -0.132396668 0.0812330917 0.269869536 -0.586656332 -0.504551947 0.460589826
0.494545549 -0.242490351 -0.313016832 0.161993682 0.364276707 0.34040311 0.610935807 -0.539668441 -0.244478047
-0.393879294 -0.114359245 0.148098931 -0.0872675627 0.412610888 0.224400401 -0.285702467 -0.632163584
-0.136099845 -0.391865671 0.336211205 0.772684395 -0.182729766 0.127955154 -0.308926612 0.105092324
-0.80243361 -0.516359627 0.321474612 0.434944749 -0.205552146 -0.228475139 -0.0817222148 -0.281838655
-0.643884242 -0.67392236 0.0744064897 -0.0534235388 0.222395748 0.128584743 0.0242721159 -0.204029217
0.160002694 0.0378276408 0.117864132 -0.522084773 0.408105046 -0.282690257 0.239106014 -0.45978108 0.441025376
-0.419919699 0.170811757 0.352968395 -0.283023328 -0.208302334 0.231051415 0.289398193 -0.284979552
-0.295967996 0.418036461 -0.122892909 -0.257582158 -0.773580551 0.502217174 -0.027842747 -0.217541754
-0.771727502 0.179023013 -0.0249979254 0.54049021 0.394968659 -0.403137058 -0.503415048 -0.171957806
-0.316353828 0.27958256 -0.46857056 0.686282396 -0.058354713 -0.192437679 -0.837704241 0.237598836 -0.59602654
0.353595346 0.352511257 -0.045918446 0.0255308729 -0.247271851 -0.190097913 -0.716281772 -0.664552093
0.417295456 -0.0732506812 0.0463813022 -0.699840009 0.0980591476 -0.552949488 -0.481114894 -0.983639836
-0.768581033 -0.168745443 0.183124885 0.377606332 -0.422532976 -0.415852815 -0.0221811887 -0.0232516378
0.237399444 0.0331573337 0.434153855 0.250665545 -0.130915821 -0.0315726474 -0.382462382 -0.296195686
0.319484949 0.409549803 0.169092789 0.122330911 0.0329187661 0.0647421628 -0.00736117316 -0.15767698
-0.470047444 -0.282096595 0.121397182 0.11169634 -0.114288174 -0.0690316856 0.387485266 0.373375356
-0.0766712055 -0.809214711 0.435857922 -0.291234225 0.491129279 -0.398051709 0.775976479 0.000720303215
-0.258019626 0.0485276096 -0.142101377 -0.123256631 -0.0169481151 0.200643629 0.0800347254 0.15731813
0.108080275 -0.445207387 0.000822681061 -0.600915551 0.525271893 -0.117599197 0.386085898 -0.273483634
-0.376132488 -0.205270469 0.428692758 0.332093447 -0.385965765 -0.15091826 0.218674541 0.268989444
0.0139378347 -0.803238094 0.666643798 -0.14859587 0.259541452 -0.655042589 0.745434463 -0.239928603
-0.181799725 0.201124176 0.175054729 0.254112601 -0.379345238 0.0206454322 -0.101789542 0.0243255626
0.198507085 -0.329800338 0.315071851 -0.334324241 0.230691656 -0.370559961 0.211933896 -0.496990919
-0.200599298 -0.354166538 0.0538423434 -0.186155722 0.278387666 0.166064709 0.357898444 0.236380577
-0.119562775 -0.824235022 0.18332994 -0.488484383 0.619646966 -0.13361755 0.731145144 -0.059728194
0.0785917267 0.0977454856 -0.426709294 -0.441523492 0.462892532 0.404230088 -0.163664922 -0.195357755
0.298341542 -0.194428474 -0.419955671 -0.919310212 0.733605921 0.225450963 0.0739478245 -0.470394999
-0.164156288 -0.349493414 0.254179925 0.0949091092 -0.054310184 -0.142861918 0.194281057 0.0570723042
0.0384058878 -0.689834774 0.419256032 -0.309816003 0.3243635 -0.38467887 0.576510429 -0.144515023 0.104584865
0.210300863 -0.192642719 -0.258345842 0.126543447 0.191928402 -0.439023316 -0.295666367 0.3093234 -0.18678759
-0.122852229 -0.638347864 0.383077025 -0.236538127 -0.108103111 -0.682359576 0.0168508589 0.0263707023
0.0726700649 -0.124316595 0.133517772 -0.453224033 0.185085312 -0.383040398 0.357029468 -0.228320614
0.298198372 -0.33045274 0.237915486 -0.119837128 -0.389938086 -0.8313694 0.471065789 0.130894706 -0.116342701
-0.669877291 0.51940906 -0.0197783727 -0.54501003 -0.94065702
    """,
)
CHARGE_OFFSETS = [0.0, 0.9899576877509446, 2.3523009146359604, 2.7361175975164027, 2.045837769809374, 0.8860849705688197, -0.07403712119681617, -1.3047149655344255, -2.7782266444637234, -3.477581226011033, -4.249693391684336, -5.226125487738582, -5.84741075745872, -7.907641490964593, 0.0, 0.0]


STEPS = ((7, 0), (9, 0), (11, 1))


def main():
    start = perf_counter()
    f = np.float32
    if np.finfo(f).nmant != 23 or f(1).view(np.uint32) != 127<<23:
        raise ArithmeticError("IEEE binary32 is required")
    if np.add(f(1), f(2**-24)) != f(1) or np.add(f(1), f(3*2**-24)) != f(1+2**-22):
        raise ArithmeticError("round-to-nearest ties-to-even is required")

    order = (0, 2, 4, 6, 8, 9, 7, 5, 1, 3, 10)
    op = AnchorSweep(STEPS, order)
    model = TiledSeed(None, op)
    v = np.ones(op.count, dtype=np.float32)
    model.fill(op, v)

    alpha, beta = 0.214637861, -0.020095509
    c = math.exp(66*0.451775605 - 43*math.log(2))
    coeff0, coeff1, coeff2 = map(f, (1+alpha, (beta-alpha)*c, -beta*c*c))
    v *= coeff0
    for k, coefficient in enumerate((coeff1, coeff2, None)):
        scaled_period(op, v, 43)
        if coefficient is not None:
            add_seed(v, model, coefficient)
        print(f"Polynomial stage {k+1}: {perf_counter()-start:.3f}s", file=sys.stderr, flush=True)
    for k in range(2):
        sweep(op, v, not k % 2)
        v /= v.max()
        print(f"Advance {k+1}: {perf_counter()-start:.3f}s", file=sys.stderr, flush=True)
    if v.min() < np.finfo(f).tiny or not np.isfinite(v.max()):
        raise ArithmeticError("trial must be positive finite binary32 normals")
    witness = AdaptiveStorage(v, model, global_budget=True)

    for k in range(2):
        sweep(op, v, not (k+2) % 2)
        print(f"Proof {k+1}: {perf_counter()-start:.3f}s", file=sys.stderr, flush=True)
    factor = witness.max_ratio(v, tile_ratio)
    # Each component group has three addition levels. In the general
    # branch loop each row can receive at most seven additions.
    additions = 2*sum(3 if group[0]<=1 else 7 for group in op.schedule)
    # A positive normal binary32 result is within half the next gap of
    # the exact sum. That gap is at most 2^-23 times the rounded result.
    exact = (factor << 20) * Fraction((1 << 24)+1, 1 << 24)**additions
    scale = 10**10
    lo, hi = 0, 4517874000
    if exact > exp_lower(Fraction(66*hi, scale)):
        raise ArithmeticError(f"declared upper endpoint was missed with factor {factor}")
    while hi-lo > 1:
        mid = (lo+hi)//2
        if exact <= exp_lower(Fraction(66*mid, scale)):
            hi = mid
        else:
            lo = mid
    print(f"Factor {factor}, orbits {op.count}, elapsed {perf_counter()-start:.3f}s",
          file=sys.stderr, flush=True)
    print(json.dumps({"interval": ["0.440", f"0.{hi:010d}"]}))


if __name__ == "__main__":
    main()
