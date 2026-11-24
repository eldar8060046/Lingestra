"""Sign taxonomy: Language > Category > optional sub-categories (Qt-free).

Persistence (store namespace 'library', JSON blobs; works with the in-memory _MemStore too):
  'taxonomy'   {"nodes": {node_id: {"name", "parent", "order", "kind"}}}   kind = 'language' | 'category'
  'placement'  {sign_id: node_id}   only for signs that were moved or created; every other sign
                                    resolves to the node named like its base category under the
                                    language 'lang_esl'.
Dictionary files are never touched. Names reuse library._clean_text (no '/', no control characters,
max 40); sibling names are unique case-insensitively (library.norm_text). Depth: a language plus at
most MAX_LEVELS category levels. 'lang_esl' can be neither deleted nor moved. Errors are LibraryError.

The sign set and the base category of a sign come from two callables given by the library
(`sign_ids()`, `base_category(sign_id)`); without them the taxonomy is a plain tree plus placement map.
Operations that would change which node an UNPLACED sign resolves to (rename, move or delete of a
direct child of the ESL language) first pin those signs in `placement`, so no sign is ever orphaned.
"""
from __future__ import annotations

import secrets

from .library import LibraryError, MAX_CATEGORY, _clean_text, norm_text

NS, K_TAX, K_PLACE = "library", "taxonomy", "placement"
LANG_ESL, LANG_ESL_NAME = "lang_esl", "Emirati Sign Language"
UNSORTED = "Unsorted"
MAX_LEVELS = 4                 # category levels below the language
KINDS = ("language", "category")


# ---------------------------------------------------------------- pure helpers (no store)
def clean_name(name) -> str:
    return _clean_text(name, "name", MAX_CATEGORY)


def category_name(raw) -> str:
    """A manifest/override category text as a valid node name ('Unsorted' when unusable)."""
    try:
        return clean_name(raw)
    except LibraryError:
        return UNSORTED


def children_of(nodes: dict, parent) -> list:
    """Child ids of `parent` (None = the languages) in display order."""
    ids = [i for i, n in nodes.items() if n["parent"] == parent]
    return sorted(ids, key=lambda i: (nodes[i]["order"], nodes[i]["name"].lower(), i))


def depth_of(nodes: dict, nid: str) -> int:
    d = 0
    while nodes[nid]["parent"] is not None:
        nid = nodes[nid]["parent"]
        d += 1
        if d > 64:
            raise LibraryError("taxonomy cycle")
    return d


def height_of(nodes: dict, nid: str) -> int:
    kids = children_of(nodes, nid)
    return 0 if not kids else 1 + max(height_of(nodes, k) for k in kids)


def subtree_ids(nodes: dict, nid: str) -> list:
    out, todo = [], [nid]
    while todo:
        x = todo.pop()
        out.append(x)
        todo.extend(children_of(nodes, x))
    return out


def path_names(nodes: dict, nid: str) -> tuple:
    out = []
    while nid is not None:
        out.append(nodes[nid]["name"])
        nid = nodes[nid]["parent"]
        if len(out) > 64:
            raise LibraryError("taxonomy cycle")
    return tuple(reversed(out))


def unique_name(name: str, taken_norm: set) -> str:
    """`name`, or `name 2`, `name 3` ... (truncated to MAX_CATEGORY) when it is already taken."""
    if norm_text(name) not in taken_norm:
        return name
    n = 2
    while True:
        suf = f" {n}"
        cand = name[:MAX_CATEGORY - len(suf)].rstrip() + suf
        if norm_text(cand) not in taken_norm:
            return cand
        n += 1


def _sanitize(raw) -> dict:
    """Keep only well-formed node records of a loaded blob."""
    nodes = {}
    src = raw.get("nodes") if isinstance(raw, dict) else None
    if not isinstance(src, dict):
        return nodes
    for i, n in src.items():
        if (isinstance(i, str) and isinstance(n, dict) and isinstance(n.get("name"), str) and n["name"]
                and n.get("kind") in KINDS and (n.get("parent") is None or isinstance(n.get("parent"), str))
                and isinstance(n.get("order"), int) and not isinstance(n.get("order"), bool)):
            nodes[i] = dict(name=n["name"], parent=n["parent"], order=n["order"], kind=n["kind"])
    changed = True                                   # drop nodes whose parent chain is broken
    while changed:
        changed = False
        for i in list(nodes):
            p = nodes[i]["parent"]
            if (p is not None and p not in nodes) or (p is None) != (nodes[i]["kind"] == "language"):
                del nodes[i]
                changed = True
    return nodes


# ---------------------------------------------------------------- taxonomy
class Taxonomy:
    def __init__(self, store, base_category=None, sign_ids=None, migrate=True):
        self.store = store
        self._base_category = base_category        # sign_id -> category text, or None for an unknown sign
        self._sign_ids = sign_ids                  # () -> iterable of every sign id
        self.listeners = []                        # callables(changed_sign_ids | None = any)
        self._nodes, have_tax = self._load_nodes()
        pl = self._load(K_PLACE)
        self._placement = {k: v for k, v in pl.items() if isinstance(k, str) and isinstance(v, str)} \
            if isinstance(pl, dict) else {}
        self._have_place = isinstance(pl, dict)
        self._have_tax = have_tax
        self._name_idx = None
        self._path_cache = {}
        if migrate:
            self.migrate()

    # ---- persistence
    def _load(self, key):
        try:
            return self.store.load_blob(NS, key)
        except Exception:
            return None

    def _load_nodes(self):
        raw = self._load(K_TAX)
        return _sanitize(raw), isinstance(raw, dict) and isinstance(raw.get("nodes"), dict)

    def _save_tax(self, actor):
        self.store.save_blob(NS, K_TAX, {"nodes": self._nodes}, actor=actor)
        self._have_tax = True

    def _save_place(self, actor):
        self.store.save_blob(NS, K_PLACE, self._placement, actor=actor)
        self._have_place = True

    def _dirty(self):
        self._name_idx = None
        self._path_cache = {}

    def _notify(self, changed=None):
        for cb in list(self.listeners):
            cb(None if changed is None else set(changed))

    # ---- queries on the tree
    def _need(self, nid):
        if not isinstance(nid, str) or nid not in self._nodes:
            raise LibraryError(f"unknown node {nid!r}")
        return self._nodes[nid]

    def node(self, nid) -> dict:
        n = self._need(nid)
        return dict(id=nid, name=n["name"], parent=n["parent"], order=n["order"], kind=n["kind"])

    def children(self, parent=None) -> list:
        """Child node ids of `parent` (None = the languages) in display order."""
        if parent is not None:
            self._need(parent)
        return children_of(self._nodes, parent)

    def path_of_node(self, nid) -> tuple:
        self._need(nid)
        if nid not in self._path_cache:
            self._path_cache[nid] = path_names(self._nodes, nid)
        return self._path_cache[nid]

    def depth(self, nid) -> int:
        self._need(nid)
        return depth_of(self._nodes, nid)

    def tree(self) -> list:
        """Nested copy: [{'id','name','kind','parent','order','children':[...]}], languages first."""
        def build(i):
            n = self._nodes[i]
            return dict(id=i, name=n["name"], kind=n["kind"], parent=n["parent"], order=n["order"],
                        children=[build(c) for c in children_of(self._nodes, i)])
        return [build(i) for i in children_of(self._nodes, None)]

    def _idx(self):
        """(parent, normalised name) -> node id."""
        if self._name_idx is None:
            self._name_idx = {(n["parent"], norm_text(n["name"])): i for i, n in self._nodes.items()}
        return self._name_idx

    def find_child(self, parent, name):
        return self._idx().get((parent, norm_text(name)))

    # ---- name / structure validation
    def _check_name(self, parent, name, exclude=None) -> str:
        name = clean_name(name)
        other = self.find_child(parent, name)
        if other is not None and other != exclude:
            raise LibraryError(f"'{name}' already exists here")
        return name

    def _new_id(self):
        while True:
            i = "c_" + secrets.token_hex(6)
            if i not in self._nodes:
                return i

    def _renumber(self, parent):
        for k, i in enumerate(children_of(self._nodes, parent)):
            self._nodes[i]["order"] = k

    def _insert(self, nid, parent, name, kind, index=None):
        sib = [i for i in children_of(self._nodes, parent) if i != nid]
        pos = len(sib) if index is None else max(0, min(int(index), len(sib)))
        self._nodes[nid] = dict(name=name, parent=parent, order=0, kind=kind)
        sib.insert(pos, nid)
        for k, i in enumerate(sib):
            self._nodes[i]["order"] = k
        self._dirty()

    # ---- signs: resolution
    def _known(self):
        return None if self._sign_ids is None else set(self._sign_ids())

    def _fallback_node(self, sid, create=True):
        """Node named like the sign's base category under ESL (created when missing)."""
        if self._base_category is None:
            return None
        raw = self._base_category(sid)
        if raw is None:
            return None
        name = category_name(raw)
        nid = self.find_child(LANG_ESL, name)
        if nid is None and create:
            nid = self._ensure_top(name, "system")
        return nid

    def node_of(self, sign_id) -> str:
        p = self._placement.get(sign_id)
        if p in self._nodes and self._nodes[p]["kind"] == "category":
            return p
        nid = self._fallback_node(sign_id)
        if nid is None:
            raise LibraryError(f"unknown sign {sign_id!r}")
        return nid

    def path_of(self, sign_id) -> tuple:
        return self.path_of_node(self.node_of(sign_id))

    def assignments(self) -> dict:
        """{sign_id: node_id} for every known sign (only placed signs without a sign list)."""
        if self._sign_ids is None:
            return {s: n for s, n in self._placement.items() if n in self._nodes}
        return {s: self.node_of(s) for s in self._sign_ids()}

    def signs_in(self, nid, recursive=False) -> list:
        self._need(nid)
        want = set(subtree_ids(self._nodes, nid)) if recursive else {nid}
        return [s for s, n in self.assignments().items() if n in want]

    # ---- migration (idempotent)
    def migrate(self, actor="system"):
        """Create lang_esl and one category node per category name used by an unplaced sign (the 21
        dictionary categories on a first open; 'My signs' etc. only when a sign needs it)."""
        tax_changed = False
        if LANG_ESL not in self._nodes:
            self._insert(LANG_ESL, None, LANG_ESL_NAME, "language")
            tax_changed = True
        if self._sign_ids is not None and self._base_category is not None:
            need = {}
            for sid in self._sign_ids():
                p = self._placement.get(sid)
                if p in self._nodes and self._nodes[p]["kind"] == "category":
                    continue
                raw = self._base_category(sid)
                if raw is not None:
                    need.setdefault(norm_text(category_name(raw)), category_name(raw))
            for key in sorted(need, key=lambda k: (need[k].lower(), need[k])):
                if self.find_child(LANG_ESL, need[key]) is None:
                    self._insert(self._new_id(), LANG_ESL, need[key], "category")
                    tax_changed = True
        if tax_changed or not self._have_tax:
            self._save_tax(actor)
        if not self._have_place:
            self._save_place(actor)
        return tax_changed

    def _ensure_top(self, name, actor, language=LANG_ESL) -> str:
        """Find or create the category `name` directly under a language (saves when created)."""
        nid = self.find_child(language, name)
        if nid is None:
            nid = self._new_id()
            self._insert(nid, language, name, "category")
            self._save_tax(actor)
        return nid

    # ---- tree edits
    def add_node(self, parent, name, actor="signer-admin") -> str:
        """New category under `parent`; parent=None creates a new language. Returns the node id."""
        if parent is None:
            kind, name = "language", self._check_name(None, name)
        else:
            self._need(parent)
            if depth_of(self._nodes, parent) + 1 > MAX_LEVELS:
                raise LibraryError(f"too deep (max {MAX_LEVELS} levels below the language)")
            kind, name = "category", self._check_name(parent, name)
        nid = self._new_id()
        self._insert(nid, parent, name, kind)
        self._save_tax(actor)
        self._notify(set())
        return nid

    def _pin_name_resolved(self, nid, actor) -> set:
        """Pin unplaced signs that resolve to `nid` by name, so a rename/move/delete cannot orphan them."""
        n = self._nodes[nid]
        if n["parent"] != LANG_ESL or self._sign_ids is None or self._base_category is None:
            return set()
        pinned = set()
        for sid in self._sign_ids():
            p = self._placement.get(sid)
            if p in self._nodes and self._nodes[p]["kind"] == "category":
                continue
            raw = self._base_category(sid)
            if raw is not None and self.find_child(LANG_ESL, category_name(raw)) == nid:
                self._placement[sid] = nid
                pinned.add(sid)
        if pinned:
            self._save_place(actor)
        return pinned

    def rename_node(self, node, name, actor="signer-admin"):
        n = self._need(node)
        name = self._check_name(n["parent"], name, exclude=node)
        if name == n["name"]:
            return
        self._pin_name_resolved(node, actor)
        n["name"] = name
        self._dirty()
        self._save_tax(actor)
        self._notify(None)

    def move_node(self, node, new_parent, index=None, actor="signer-admin"):
        """Move `node` under `new_parent` at position `index` (None = last). Languages cannot be moved."""
        n = self._need(node)
        if n["kind"] == "language" or node == LANG_ESL:
            raise LibraryError("a language cannot be moved")
        self._need(new_parent)
        if new_parent in subtree_ids(self._nodes, node):
            raise LibraryError("cannot move a node into itself or its own sub-tree")
        if depth_of(self._nodes, new_parent) + 1 + height_of(self._nodes, node) > MAX_LEVELS:
            raise LibraryError(f"too deep (max {MAX_LEVELS} levels below the language)")
        self._check_name(new_parent, n["name"], exclude=node)
        old_parent = n["parent"]
        self._pin_name_resolved(node, actor)
        self._insert(node, new_parent, n["name"], n["kind"], index)
        if old_parent != new_parent:
            self._renumber(old_parent)
        self._save_tax(actor)
        self._notify(None)

    def reorder(self, parent, ordered_ids, actor="signer-admin"):
        """Put the listed children of `parent` first, in that order (unlisted siblings keep their order after)."""
        if parent is not None:
            self._need(parent)
        cur = children_of(self._nodes, parent)
        ordered = list(dict.fromkeys(ordered_ids))
        for i in ordered:
            if i not in cur:
                raise LibraryError(f"{i!r} is not a child of {parent!r}")
        for k, i in enumerate(ordered + [c for c in cur if c not in ordered]):
            self._nodes[i]["order"] = k
        self._dirty()
        self._save_tax(actor)
        self._notify(set())

    def delete_node(self, node, move_signs_to=None, actor="signer-admin"):
        """Delete `node`. Its signs go to `move_signs_to` (a category; a language means that language's
        'Unsorted') or, by default, to its parent (a top-level category's parent is a language, so 'Unsorted').
        Its child nodes are re-parented to the same destination (names made unique, depth checked first).
        No sign is ever lost. lang_esl cannot be deleted."""
        n = self._need(node)
        if node == LANG_ESL:
            raise LibraryError("the Emirati Sign Language node cannot be deleted")
        sub = set(subtree_ids(self._nodes, node))
        dest = move_signs_to if move_signs_to is not None else n["parent"]
        kids = children_of(self._nodes, node)
        signs = self.signs_in(node)
        if dest is None:
            if kids or signs:
                raise LibraryError("choose where its signs and sub-categories go")
        else:
            self._need(dest)
            if dest in sub:
                raise LibraryError("cannot move signs into the node being deleted")
            base = depth_of(self._nodes, dest) + 1
            if any(base + height_of(self._nodes, k) > MAX_LEVELS for k in kids):
                raise LibraryError(f"too deep (max {MAX_LEVELS} levels below the language)")
        # signs first (explicit placement), then the structure
        if signs:
            tgt = dest if self._nodes[dest]["kind"] == "category" else self._ensure_unsorted(dest, actor)
            for s in signs:
                self._placement[s] = tgt
            self._save_place(actor)
        taken = {norm_text(self._nodes[i]["name"]) for i in children_of(self._nodes, dest) if i != node} if dest else set()
        for k in kids:
            nm = unique_name(self._nodes[k]["name"], taken)
            taken.add(norm_text(nm))
            self._nodes[k]["name"] = nm
            self._nodes[k]["parent"] = dest
            self._nodes[k]["order"] = 10 ** 6 + self._nodes[k]["order"]
        del self._nodes[node]
        self._dirty()
        self._renumber(dest)
        self._renumber(n["parent"])
        self._save_tax(actor)
        self._notify(None)

    def _ensure_unsorted(self, language, actor) -> str:
        return self._ensure_top(UNSORTED, actor, language)

    # ---- signs
    def _check_signs(self, ids, node_id):
        n = self._need(node_id)
        if n["kind"] != "category":
            raise LibraryError("signs can only be placed in a category")
        known = self._known()
        for s in ids:
            if not isinstance(s, str) or not s or (known is not None and s not in known):
                raise LibraryError(f"unknown sign {s!r}")

    def move_sign(self, sign_id, node_id, actor="signer-admin"):
        self.move_signs([sign_id], node_id, actor)

    def move_signs(self, ids, node_id, actor="signer-admin"):
        """Place many signs in one category with ONE store write."""
        ids = list(dict.fromkeys(ids))
        self._check_signs(ids, node_id)
        if not ids:
            return
        for s in ids:
            self._placement[s] = node_id
        self._save_place(actor)
        self._notify(set(ids))

    def set_sign_category(self, sign_id, name, actor="signer-admin") -> str:
        """Place a sign in the top-level category `name` of ESL (created when missing); returns its node id.
        Used by SignLibrary.update(category=...) and add_recorded()."""
        name = clean_name(name)
        known = self._known()
        if known is not None and sign_id not in known:
            raise LibraryError(f"unknown sign {sign_id!r}")
        nid = self._ensure_top(name, actor)
        self._placement[sign_id] = nid
        self._save_place(actor)
        self._notify({sign_id})
        return nid

    def forget_sign(self, sign_id, actor="signer-admin"):
        """Drop the placement of a sign (reset to its base category, or the sign was deleted)."""
        if sign_id in self._placement:
            del self._placement[sign_id]
            self._save_place(actor)
            self._notify({sign_id})
