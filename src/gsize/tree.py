"""Nearest relatives on a big tree, without an all-pairs distance matrix.

Why: with ~66,000 genomes, a full distance matrix would have 66,000² = 4.4 billion
numbers (~35 GB). Instead we walk the tree.

Idea (two passes over the tree):
  1. Bottom-up: for every node, remember the closest ALLOWED tip below it (distance,
     tip, group), plus the closest one from a DIFFERENT group (second best). "Allowed"
     = e.g. the training mOTUs of a cross-validation fold.
  2. For each query tip: walk up towards the root. At each ancestor, look into the
     sibling branches: the closest allowed tip there is (distance walked so far +
     branch length + best distance stored in that sibling). Skip tips of the query's
     own group (e.g. its own family when that family is held out) by taking the
     "second best" whenever the best one belongs to the same group.
     Stop early when the distance walked up is already larger than the best found.
This gives the EXACT nearest allowed relative (checked against brute force), in seconds
instead of hours.
"""
import numpy as np
from skbio import TreeNode


class RelativeFinder:
    def __init__(self, newick_path, tips):
        """Read the tree, keep only `tips` (mOTU IDs), and store it as arrays."""
        tree = TreeNode.read(newick_path, convert_underscores=False)
        tree = tree.shear(list(tips))
        tree.prune()
        nodes = list(tree.postorder(include_self=True))      # children before parents
        index = {id(n): i for i, n in enumerate(nodes)}
        self.n = len(nodes)
        self.parent = np.full(self.n, -1)
        self.bl = np.zeros(self.n)                             # branch length to parent
        self.children = [[] for _ in range(self.n)]
        self.tip_of = {}                                       # mOTU id -> node index
        for i, nd in enumerate(nodes):
            self.bl[i] = nd.length or 0.0
            if nd.parent is not None:
                p = index[id(nd.parent)]
                self.parent[i] = p
                self.children[p].append(i)
            if nd.is_tip():
                self.tip_of[nd.name] = i
        self.order = np.arange(self.n)                         # postorder = 0..n-1
        # FastTree can produce slightly NEGATIVE branch lengths (an artifact). Then the
        # early stop below is not safe (walking further up could make distances shorter),
        # so we only use it if all branch lengths are >= 0.
        self.early_stop = bool((self.bl >= 0).all())

    def nearest(self, query, allowed, group=None):
        """For each mOTU in `query`: distance to and name of the nearest mOTU in
        `allowed` that is not itself and (if `group` is given, dict mOTU -> label)
        not in the same group. Returns two lists: distances, names (NaN/None if none)."""
        INF = np.inf
        b1d = np.full(self.n, INF); b1t = np.full(self.n, -1); b1g = np.full(self.n, None, object)
        b2d = np.full(self.n, INF); b2t = np.full(self.n, -1)
        names = {v: k for k, v in self.tip_of.items()}
        allowed_idx = {self.tip_of[g] for g in allowed if g in self.tip_of}
        grp = (lambda i: group.get(names[i])) if group is not None else (lambda i: i)
        # pass 1: bottom-up
        for i in self.order:
            if not self.children[i]:
                if i in allowed_idx:
                    b1d[i], b1t[i], b1g[i] = 0.0, i, grp(i)
                continue
            cands = []
            for c in self.children[i]:
                if b1t[c] >= 0:
                    cands.append((b1d[c] + self.bl[c], b1t[c], b1g[c]))
                if b2t[c] >= 0:
                    cands.append((b2d[c] + self.bl[c], b2t[c], grp(b2t[c])))
            if not cands:
                continue
            cands.sort(key=lambda x: x[0])
            b1d[i], b1t[i], b1g[i] = cands[0]
            for dd, tt, gg in cands[1:]:
                if gg != cands[0][2]:
                    b2d[i], b2t[i] = dd, tt
                    break
        # pass 2: walk up from each query tip
        out_d, out_n = [], []
        for g in query:
            q = self.tip_of.get(g)
            if q is None:
                out_d.append(np.nan); out_n.append(None); continue
            qg = grp(q)
            best, bt, cur, up = INF, -1, q, 0.0
            while self.parent[cur] >= 0 and (up < best or not self.early_stop):
                p = self.parent[cur]
                up += self.bl[cur]
                for c in self.children[p]:
                    if c == cur:
                        continue
                    if b1t[c] >= 0 and b1g[c] != qg and b1t[c] != q:
                        d, t = b1d[c], b1t[c]
                    elif b2t[c] >= 0 and b2t[c] != q:
                        d, t = b2d[c], b2t[c]
                    else:
                        continue
                    if up + self.bl[c] + d < best:
                        best, bt = up + self.bl[c] + d, t
                cur = p
            out_d.append(best if bt >= 0 else np.nan)
            out_n.append(names[bt] if bt >= 0 else None)
        return out_d, out_n

    def nearest_k(self, query, allowed, k=5, group=None):
        """Like nearest(), but the k nearest allowed relatives (sorted by distance).

        Same two passes. Instead of 'best + second best from another group', every node
        keeps a short sorted list of the closest allowed tips below it, with at most k tips
        per group and at most 2k tips in total. That is always enough: a query of group g
        needs k tips NOT in g; at most k of the 2k stored tips can be in g, so at least k
        remain (and a further tip of a group that already has k stored can never be needed).
        Returns two arrays of shape (len(query), k): distances and names (NaN / None if fewer).
        """
        names = {v: kk for kk, v in self.tip_of.items()}
        allowed_idx = {self.tip_of[g] for g in allowed if g in self.tip_of}
        grp = (lambda i: group.get(names[i])) if group is not None else (lambda i: i)
        gcache = {}

        def G(i):
            if i not in gcache:
                gcache[i] = grp(i)
            return gcache[i]

        def trim(cands):
            """sort by distance, keep <= k per group and <= 2k in total"""
            cands.sort(key=lambda x: x[0])
            out, per = [], {}
            for d, t in cands:
                g_ = G(t)
                if per.get(g_, 0) < k:
                    out.append((d, t))
                    per[g_] = per.get(g_, 0) + 1
                    if len(out) == 2 * k:
                        break
            return out

        # pass 1: bottom-up lists (distance from the node down to the tip)
        lists = [None] * self.n
        for i in self.order:
            if not self.children[i]:
                lists[i] = [(0.0, i)] if i in allowed_idx else []
                continue
            cands = []
            for c in self.children[i]:
                cands.extend((d + self.bl[c], t) for d, t in lists[c])
            lists[i] = trim(cands)

        # pass 2: walk up from each query tip and collect candidates from sibling branches
        D = np.full((len(query), k), np.nan)
        N = np.full((len(query), k), None, dtype=object)
        for qi, g in enumerate(query):
            q = self.tip_of.get(g)
            if q is None:
                continue
            qg = G(q)
            best = []                                   # sorted list of (distance, tip)
            cur, up = q, 0.0
            while self.parent[cur] >= 0:
                p = self.parent[cur]
                up += self.bl[cur]
                if self.early_stop and len(best) == k and up >= best[-1][0]:
                    break
                for c in self.children[p]:
                    if c == cur or not lists[c]:
                        continue
                    base = up + self.bl[c]
                    if len(best) == k and base + lists[c][0][0] >= best[-1][0]:
                        continue                          # nothing in this branch can enter
                    for d, t in lists[c]:
                        dd = base + d
                        if len(best) == k and dd >= best[-1][0]:
                            break                         # list is sorted: rest is farther
                        if t == q or G(t) == qg:
                            continue
                        best.append((dd, t))
                        best.sort(key=lambda x: x[0])
                        del best[k:]
                cur = p
            for j, (d, t) in enumerate(best):
                D[qi, j], N[qi, j] = d, names[t]
        return D, N
