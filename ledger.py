"""Simulated permissioned ledger for anchoring alerts + explanations.

* Records stay OFF-chain (the 'store'); only a Merkle root per batch is committed ON-chain.
* Leaf = SHA-256( 0x00 || canonical_json(anchor_view) ); inner node = SHA-256( 0x01 || L || R ) (domain separation).
* Blocks are hash-linked; each block is approved by a quorum (2f+1 of n=3f+1 validators) - PBFT-style quorum rule.
* Validator 'signatures' are HMAC-SHA256 tags (a stand-in for digital signatures; verification therefore needs the keys).
* Network latency is NOT measured: it is an explicit parameter (3 message phases x one-way delay L).

Anchoring schemes (what is hashed into the leaf):
  A  alert only                      (id, row, predicted class, score)
  B  alert + explanation vector
  C  alert + explanation + model hash (+ model registered on-chain)  <- proposed
"""
import hashlib, hmac, json, time
import numpy as np


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def H(b):
    return hashlib.sha256(b).digest()


def leaf_hash(view):
    return H(b"\x00" + canon(view))


def node_hash(l, r):
    return H(b"\x01" + l + r)


def merkle_levels(leaves):
    levels = [list(leaves)]; cur = list(leaves)
    while len(cur) > 1:
        if len(cur) % 2:
            cur = cur + [cur[-1]]
        cur = [node_hash(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
        levels.append(cur)
    return levels


def merkle_root(leaves):
    return merkle_levels(leaves)[-1][0] if leaves else H(b"")


def merkle_proof(levels, idx):
    proof = []
    for lvl in levels[:-1]:
        lv = lvl if len(lvl) % 2 == 0 else lvl + [lvl[-1]]
        proof.append((lv[idx ^ 1], (idx ^ 1) > idx)); idx //= 2
    return proof


def verify_proof(leaf, proof, root):
    cur = leaf
    for sib, sib_is_right in proof:
        cur = node_hash(cur, sib) if sib_is_right else node_hash(sib, cur)
    return cur == root


def anchor_view(rec, scheme):
    v = {k: rec[k] for k in ("alert_id", "row", "pred_class", "score")}
    if scheme in ("B", "C"):
        v["explanation"] = rec["explanation"]
    if scheme == "C":
        v["model_hash"] = rec["model_hash"]
    return v


def make_record(alert, model_hash, ndigits=6):
    return dict(alert_id=alert["alert_id"], row=int(alert["row"]), pred_class=int(alert["pred"]), score=round(float(alert["score"]), 4),
                explanation=dict(phi=[round(float(v), ndigits) for v in alert["phi"]], base=round(float(alert["base"]), ndigits)),
                model_hash=model_hash)


class Ledger:
    def __init__(self, scheme, n_validators=4, seed=0):
        self.scheme = scheme; self.n = n_validators; self.f = (n_validators - 1) // 3; self.quorum = 2 * self.f + 1
        self.keys = [hashlib.sha256(f"validator-{i}-{seed}".encode()).digest() for i in range(n_validators)]
        self.chain, self.levels, self.store, self.index = [], [], {}, {}
        self.pending = []   # (alert_id, leaf)
        self.registry = None
        self._append_block(ids=[], leaves=[], extra={"genesis": True})

    # ------------------------------------------------------------------ blocks / consensus
    def _sign(self, i, msg):
        return hmac.new(self.keys[i], msg, hashlib.sha256).hexdigest()

    @staticmethod
    def block_hash(header):
        return H(canon(header)).hex()

    def _append_block(self, ids, leaves, extra=None, timing=None):
        prev = self.chain[-1]["hash"] if self.chain else "0" * 64
        root = merkle_root(leaves).hex() if leaves else H(b"").hex()
        header = dict(height=len(self.chain), prev=prev, root=root, n=len(ids), ts=len(self.chain))   # logical timestamp
        if extra:
            header["extra"] = extra
        bh = self.block_hash(header)
        t0 = time.perf_counter()
        sigs = []
        for i in range(self.n):                                       # each validator: re-derive root, check link, sign
            ok_root = (merkle_root(leaves).hex() if leaves else H(b"").hex()) == root
            ok_link = prev == (self.chain[-1]["hash"] if self.chain else "0" * 64)
            if ok_root and ok_link:
                sigs.append((i, self._sign(i, bh.encode())))
        if timing is not None:
            timing["validators_total_s"] = time.perf_counter() - t0
        assert len(sigs) >= self.quorum
        blk = dict(header=header, hash=bh, sigs=sigs[: self.quorum + (self.n - self.quorum)], ids=list(ids))
        self.chain.append(blk); self.levels.append(merkle_levels(leaves) if leaves else [[H(b"")]])
        for j, a in enumerate(ids):
            self.index[a] = (len(self.chain) - 1, j)
        return blk

    def register_model(self, model_hash, schema_hash):
        if self.scheme == "C":
            self.registry = dict(model_hash=model_hash, schema=schema_hash)
            self._append_block([], [], extra={"model_registration": self.registry})

    def submit(self, rec):
        self.store[rec["alert_id"]] = rec
        self.pending.append((rec["alert_id"], leaf_hash(anchor_view(rec, self.scheme))))

    def seal(self):
        if not self.pending:
            return None
        ids = [a for a, _ in self.pending]; leaves = [l for _, l in self.pending]; self.pending = []
        timing = {}; t0 = time.perf_counter()
        blk = self._append_block(ids, leaves, timing=timing)
        timing["seal_total_s"] = time.perf_counter() - t0
        return blk, timing

    def block_bytes(self, blk):
        return len(canon(dict(header=blk["header"], hash=blk["hash"], sigs=blk["sigs"], ids=blk["ids"])))

    # ------------------------------------------------------------------ auditing
    def verify_chain(self, chain=None):
        chain = chain or self.chain
        for k, b in enumerate(chain):
            if self.block_hash(b["header"]) != b["hash"]:
                return False, k, "block hash mismatch"
            if k > 0 and b["header"]["prev"] != chain[k - 1]["hash"]:
                return False, k, "broken hash link"
            good = sum(1 for i, s in b["sigs"] if hmac.compare_digest(s, self._sign(i, b["hash"].encode())))
            if good < self.quorum:
                return False, k, "insufficient valid validator signatures"
        return True, None, "ok"

    def proof_for(self, alert_id):
        h, j = self.index[alert_id]
        return h, merkle_proof(self.levels[h], j)

    def verify_record(self, rec):
        """Audit one presented (off-chain) record against the chain. Returns (ok, reason)."""
        a = rec.get("alert_id")
        if a not in self.index:
            return False, "not anchored"
        h, proof = self.proof_for(a)
        leaf = leaf_hash(anchor_view(rec, self.scheme))
        if not verify_proof(leaf, proof, bytes.fromhex(self.chain[h]["header"]["root"])):
            return False, "merkle proof failed"
        if self.scheme == "C" and self.registry and rec.get("model_hash") != self.registry["model_hash"]:
            return False, "model hash not the registered one"
        return True, "ok"

    def completeness(self):
        """Every id the chain says exists must be present in the off-chain store."""
        return [a for a in self.index if a not in self.store]

    def audit_model(self, model_bytes):
        if self.scheme != "C" or not self.registry:
            return None   # scheme has no model registry: check not possible
        return hashlib.sha256(model_bytes).hexdigest() == self.registry["model_hash"]
