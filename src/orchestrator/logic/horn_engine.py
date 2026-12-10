"""First-order definite-clause (Horn / Datalog) knowledge base with XAI proofs.

* Terms are constants (``sh_1042``) or variables (upper-case first letter, ``S``).
* No function symbols, so the Herbrand base is finite and both inference modes
  terminate: forward chaining reaches a fixpoint, backward chaining is *tabled*.
* Backward chaining uses SLD resolution with variant tabling and fixpoint
  iteration. A plain loop check (cutting a sub-goal that is a variant of an
  ancestor) is incomplete for left-recursive rules; tabling re-evaluates until
  the answer tables stop growing, which is sound and complete for Datalog.
* Every answer carries a :class:`Proof` recording the rule that fired, the
  variable bindings (in the rule's own variable names) and the premises.

Compliance checks are written as positive rules (``requires/2``,
``satisfied/2``); the closed-world step "required but not provable" happens
outside the logic in :func:`check_compliance`, keeping the KB monotonic and
decidable (see ADR-01).
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field

from orchestrator.core.schemas import ComplianceReport, ProofNode, RequirementCheck


@dataclass(frozen=True, slots=True)
class Var:
    """Logic variable."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Const:
    """Constant symbol."""

    name: str

    def __str__(self) -> str:
        return self.name


Term = Var | Const
Substitution = dict[Var, Term]


@dataclass(frozen=True, slots=True)
class Atom:
    """Predicate applied to terms."""

    predicate: str
    args: tuple[Term, ...]

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(str(a) for a in self.args)})"

    @property
    def is_ground(self) -> bool:
        """True if the atom contains no variables."""
        return all(isinstance(a, Const) for a in self.args)

    def variables(self) -> set[Var]:
        """Variables occurring in the atom."""
        return {a for a in self.args if isinstance(a, Var)}


@dataclass(frozen=True, slots=True)
class Rule:
    """Definite clause ``head :- body_1, ..., body_n``."""

    head: Atom
    body: tuple[Atom, ...]
    name: str

    def __str__(self) -> str:
        return f"{self.head} :- {', '.join(str(b) for b in self.body)}"


@dataclass(frozen=True)
class Proof:
    """Derivation of a ground atom (immutable, shareable between answers)."""

    atom: Atom
    rule: str
    bindings: tuple[tuple[str, str], ...] = ()
    premises: tuple[Proof, ...] = ()

    def to_model(self) -> ProofNode:
        """Convert to the serialisable :class:`ProofNode`."""
        return ProofNode(
            goal=str(self.atom),
            rule=self.rule,
            substitution=dict(self.bindings),
            children=[p.to_model() for p in self.premises],
        )

    def depth(self) -> int:
        """Height of the proof tree (facts have depth 1)."""
        return 1 + max((p.depth() for p in self.premises), default=0)

    def rules_used(self) -> set[str]:
        """Names of all rules fired anywhere in the proof."""
        out = {self.rule} if self.rule != "fact" else set()
        for p in self.premises:
            out |= p.rules_used()
        return out


# --------------------------------------------------------------------------- parsing

_ATOM_RE = re.compile(r"\s*([a-z][a-zA-Z0-9_]*)\s*\(([^()]*)\)\s*")
_TERM_RE = re.compile(r"^[A-Za-z0-9_]+$")


def parse_term(token: str) -> Term:
    """Parse ``S`` / ``_X`` as variables and ``hamburg`` / ``10000`` as constants."""
    token = token.strip()
    if not _TERM_RE.match(token):
        raise ValueError(f"invalid term {token!r}")
    return Var(token) if token[0].isupper() or token[0] == "_" else Const(token)


def parse_atom(text: str) -> Atom:
    """Parse ``pred(a, B)``."""
    m = _ATOM_RE.fullmatch(text)
    if not m:
        raise ValueError(f"invalid atom {text!r}")
    args = tuple(parse_term(t) for t in m.group(2).split(",")) if m.group(2).strip() else ()
    if not args:
        raise ValueError(f"atom needs at least one argument: {text!r}")
    return Atom(m.group(1), args)


def _split_body(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    if "".join(current).strip():
        parts.append("".join(current))
    return parts


def parse_clause(text: str, name: str | None = None) -> Atom | Rule:
    """Parse a fact ``p(a)`` or rule ``h(X) :- b(X), c(X)`` (trailing ``.`` optional)."""
    text = text.strip().rstrip(".")
    if ":-" not in text:
        return parse_atom(text)
    head_txt, body_txt = text.split(":-", 1)
    head = parse_atom(head_txt)
    body = tuple(parse_atom(b) for b in _split_body(body_txt))
    return Rule(head, body, name or f"{head.predicate}/{len(head.args)}")


# --------------------------------------------------------------------------- unification


def walk(term: Term, theta: Mapping[Var, Term]) -> Term:
    """Follow variable bindings to their representative."""
    while isinstance(term, Var) and term in theta:
        term = theta[term]
    return term


def substitute(atom: Atom, theta: Mapping[Var, Term]) -> Atom:
    """Apply a substitution to an atom."""
    return Atom(atom.predicate, tuple(walk(a, theta) for a in atom.args))


def unify(x: Atom, y: Atom, theta: Substitution | None = None) -> Substitution | None:
    """Most general unifier of two atoms extending ``theta`` (``None`` if none exists).

    Without function symbols the occurs check is unnecessary: a variable can only
    be bound to a constant or another variable.
    """
    if x.predicate != y.predicate or len(x.args) != len(y.args):
        return None
    result: Substitution = dict(theta) if theta else {}
    for a, b in zip(x.args, y.args, strict=True):
        a = walk(a, result)
        b = walk(b, result)
        if a == b:
            continue
        if isinstance(a, Var):
            result[a] = b
        elif isinstance(b, Var):
            result[b] = a
        else:
            return None
    return result


_fresh = itertools.count()


def standardize_apart(rule: Rule) -> tuple[Rule, dict[Var, Var]]:
    """Rename all rule variables to fresh names; also return ``fresh -> original``."""
    suffix = next(_fresh)
    variables = rule.head.variables().union(*(b.variables() for b in rule.body))
    renaming: dict[Var, Term] = {v: Var(f"{v.name}__{suffix}") for v in variables}
    back = {Var(f"{v.name}__{suffix}"): v for v in variables}
    renamed = Rule(
        substitute(rule.head, renaming),
        tuple(substitute(b, renaming) for b in rule.body),
        rule.name,
    )
    return renamed, back


def _variant_key(atom: Atom) -> tuple[str, tuple[str, ...]]:
    """Canonical key identifying atoms equal up to variable renaming."""
    names: dict[Var, str] = {}
    parts: list[str] = []
    for a in atom.args:
        if isinstance(a, Var):
            parts.append(names.setdefault(a, f"?{len(names)}"))
        else:
            parts.append(a.name)
    return atom.predicate, tuple(parts)


# --------------------------------------------------------------------------- knowledge base


@dataclass
class AskResult:
    """Answers to a query: one binding set and one proof per distinct ground answer."""

    query: Atom
    answers: list[tuple[dict[str, str], Proof]] = field(default_factory=list)

    @property
    def proven(self) -> bool:
        """True if at least one answer exists."""
        return bool(self.answers)


class KnowledgeBase:
    """TELL/ASK interface over facts and definite rules."""

    def __init__(self, max_iterations: int = 200) -> None:
        self._facts: dict[str, set[Atom]] = defaultdict(set)
        self._rules: dict[str, list[Rule]] = defaultdict(list)
        self._max_iterations = max_iterations
        self._table: dict[tuple[str, tuple[str, ...]], dict[Atom, Proof]] = {}
        self._complete: set[tuple[str, tuple[str, ...]]] = set()
        self._evaluated: set[tuple[str, tuple[str, ...]]] = set()

    # ------------------------------------------------------------------ TELL
    def tell(self, clause: str | Atom | Rule, name: str | None = None) -> None:
        """Add a ground fact or a range-restricted rule."""
        item = parse_clause(clause, name) if isinstance(clause, str) else clause
        if isinstance(item, Atom):
            if not item.is_ground:
                raise ValueError(f"facts must be ground: {item}")
            self._facts[item.predicate].add(item)
        else:
            body_vars = set().union(*(b.variables() for b in item.body))
            missing = item.head.variables() - body_vars
            if missing:
                names = ", ".join(sorted(v.name for v in missing))
                raise ValueError(f"rule {item.name} is not range-restricted (unbound: {names})")
            self._rules[item.head.predicate].append(item)
        self._invalidate()

    def tell_many(self, clauses: Iterable[str]) -> None:
        """Add several clauses."""
        for c in clauses:
            self.tell(c)

    def _invalidate(self) -> None:
        self._table.clear()
        self._complete.clear()

    @property
    def facts(self) -> set[Atom]:
        """All explicitly told facts."""
        return set().union(*self._facts.values()) if self._facts else set()

    @property
    def rules(self) -> list[Rule]:
        """All rules."""
        return [r for rs in self._rules.values() for r in rs]

    def copy(self) -> KnowledgeBase:
        """Shallow copy (facts and rules) without memo tables."""
        kb = KnowledgeBase(self._max_iterations)
        for pred, atoms in self._facts.items():
            kb._facts[pred] = set(atoms)
        for pred, rules in self._rules.items():
            kb._rules[pred] = list(rules)
        return kb

    # ------------------------------------------------------------------ forward chaining
    def forward_chain(self) -> dict[Atom, Proof]:
        """Semi-naive forward chaining to the least fixpoint.

        Returns every derivable ground atom with the first proof found. Each round
        only fires rules that use at least one atom derived in the previous round,
        avoiding redundant re-derivation.
        """
        known: dict[Atom, Proof] = {a: Proof(a, "fact") for a in self.facts}
        by_pred: dict[str, set[Atom]] = defaultdict(set)
        for a in known:
            by_pred[a.predicate].add(a)
        delta: set[Atom] = set(known)
        rules = self.rules
        while delta:
            new: dict[Atom, Proof] = {}
            for rule in rules:
                for i in range(len(rule.body)):
                    if not any(d.predicate == rule.body[i].predicate for d in delta):
                        continue
                    for theta, premises in self._match_body(rule.body, {}, by_pred, delta, i, 0):
                        head = substitute(rule.head, theta)
                        if head in known or head in new:
                            continue
                        new[head] = Proof(
                            head,
                            rule.name,
                            tuple(sorted((v.name, str(walk(v, theta))) for v in _rule_vars(rule))),
                            tuple(known[p] for p in premises),
                        )
            for atom, proof in new.items():
                known[atom] = proof
                by_pred[atom.predicate].add(atom)
            delta = set(new)
        return known

    def _match_body(
        self,
        body: tuple[Atom, ...],
        theta: Substitution,
        by_pred: Mapping[str, set[Atom]],
        delta: set[Atom],
        delta_pos: int,
        pos: int,
    ) -> Iterator[tuple[Substitution, list[Atom]]]:
        if pos == len(body):
            yield theta, []
            return
        goal = substitute(body[pos], theta)
        pool = delta if pos == delta_pos else by_pred.get(goal.predicate, set())
        for fact in pool:
            if fact.predicate != goal.predicate:
                continue
            theta2 = unify(goal, fact, theta)
            if theta2 is None:
                continue
            for theta3, rest in self._match_body(body, theta2, by_pred, delta, delta_pos, pos + 1):
                yield theta3, [fact, *rest]

    # ------------------------------------------------------------------ backward chaining
    def ask(self, query: str | Atom) -> AskResult:
        """Goal-driven proof search returning all answers with proof trees."""
        goal = parse_atom(query) if isinstance(query, str) else query
        key = _variant_key(goal)
        if key not in self._complete:
            previous = -1
            for _ in range(self._max_iterations):
                self._evaluated = set()
                self._solve(goal)
                size = sum(len(t) for t in self._table.values())
                if size == previous:
                    break
                previous = size
            self._complete |= set(self._table)
        result = AskResult(goal)
        for answer, proof in self._table.get(key, {}).items():
            theta = unify(goal, answer)
            if theta is None:  # pragma: no cover - table entries always unify with their key
                continue
            bindings = {v.name: str(walk(v, theta)) for v in goal.variables()}
            result.answers.append((bindings, proof))
        result.answers.sort(key=lambda bp: sorted(bp[0].items()))
        return result

    def prove(self, query: str | Atom) -> Proof | None:
        """Return one proof of a (typically ground) query, or ``None``."""
        res = self.ask(query)
        return res.answers[0][1] if res.answers else None

    def _solve(self, goal: Atom) -> dict[Atom, Proof]:
        key = _variant_key(goal)
        table = self._table.setdefault(key, {})
        if key in self._complete or key in self._evaluated:
            # Complete table, or re-entry (recursion / already done this iteration):
            # use the answers found so far; the outer fixpoint loop fills the gaps.
            return table
        self._evaluated.add(key)
        for fact in self._facts.get(goal.predicate, ()):
            if fact not in table and unify(goal, fact) is not None:
                table[fact] = Proof(fact, "fact")
        for rule in self._rules.get(goal.predicate, ()):
            fresh, back = standardize_apart(rule)
            theta = unify(fresh.head, goal)
            if theta is None:
                continue
            for theta_body, premises in self._solve_body(fresh.body, theta):
                answer = substitute(fresh.head, theta_body)
                if answer in table or not answer.is_ground:
                    continue
                bindings = tuple(
                    sorted((orig.name, str(walk(fv, theta_body))) for fv, orig in back.items())
                )
                table[answer] = Proof(answer, rule.name, bindings, tuple(premises))
        return table

    def _solve_body(
        self, body: tuple[Atom, ...], theta: Substitution
    ) -> Iterator[tuple[Substitution, list[Proof]]]:
        if not body:
            yield theta, []
            return
        first = substitute(body[0], theta)
        answers = list(self._solve(first).items())  # snapshot: table may grow underneath
        for answer, proof in answers:
            theta2 = unify(first, answer, theta)
            if theta2 is None:
                continue
            for theta3, rest in self._solve_body(body[1:], theta2):
                yield theta3, [proof, *rest]


def _rule_vars(rule: Rule) -> set[Var]:
    return rule.head.variables().union(*(b.variables() for b in rule.body))


# --------------------------------------------------------------------------- DACH domain rules

DACH_COMPLIANCE_RULES: tuple[tuple[str, str], ...] = (
    # Geography: multi-hop city -> country -> customs-union membership.
    ("geo_origin", "origin_country(S, C) :- origin_city(S, X), located_in(X, C)"),
    ("geo_destination", "destination_country(S, C) :- destination_city(S, X), located_in(X, C)"),
    ("border_export", "crosses_customs_border(S) :- origin_country(S, A), destination_country(S, B), eu_member(A), non_eu(B)"),
    ("border_import", "crosses_customs_border(S) :- origin_country(S, A), destination_country(S, B), non_eu(A), eu_member(B)"),
    # Obligations.
    ("req_customs", "requires(S, customs_declaration) :- crosses_customs_border(S)"),
    ("req_temp_log", "requires(S, temperature_log) :- carries(S, G), temperature_sensitive(G)"),
    ("req_gdp", "requires(S, gdp_carrier) :- carries(S, G), gdp_regulated(G)"),
    ("req_adr", "requires(S, adr_carrier) :- carries(S, G), dangerous_good(G)"),
    ("req_dual_approval", "requires(S, dual_approval) :- high_value(S)"),
    ("req_residency", "requires(S, eu_data_residency) :- processes_personal_data(S)"),
    ("req_export_license", "requires(S, export_license) :- carries(S, dual_use), crosses_customs_border(S)"),
    # Satisfaction.
    ("sat_customs", "satisfied(S, customs_declaration) :- has_doc(S, customs_declaration)"),
    ("sat_temp_log_doc", "satisfied(S, temperature_log) :- has_doc(S, temperature_log)"),
    ("sat_temp_log_telemetry", "satisfied(S, temperature_log) :- booked_with(S, K), provides(K, live_telemetry)"),
    ("sat_gdp", "satisfied(S, gdp_carrier) :- booked_with(S, K), certified(K, gdp)"),
    ("sat_adr", "satisfied(S, adr_carrier) :- booked_with(S, K), certified(K, adr)"),
    ("sat_dual_approval", "satisfied(S, dual_approval) :- approved_by(S, finance), approved_by(S, compliance)"),
    ("sat_residency", "satisfied(S, eu_data_residency) :- data_hosted_in(S, C), eu_member(C)"),
    ("sat_export_license", "satisfied(S, export_license) :- has_doc(S, export_license)"),
)  # fmt: skip

DACH_BASE_FACTS: tuple[str, ...] = (
    *(f"eu_member({c})" for c in ("de", "at", "nl", "it", "fr", "cz", "pl", "ie", "be")),
    *(f"non_eu({c})" for c in ("ch", "uk", "no", "tr", "us", "sg")),
    *(
        f"located_in({city}, {country})"
        for city, country in (
            ("hamburg", "de"), ("bremen", "de"), ("frankfurt", "de"), ("stuttgart", "de"),
            ("koeln", "de"), ("leipzig", "de"), ("duisburg", "de"), ("nuernberg", "de"),
            ("wien", "at"), ("linz", "at"), ("graz", "at"), ("salzburg", "at"),
            ("zuerich", "ch"), ("basel", "ch"), ("genf", "ch"), ("bern", "ch"),
            ("rotterdam", "nl"), ("mailand", "it"), ("lyon", "fr"), ("prag", "cz"),
            ("warschau", "pl"), ("dublin", "ie"), ("london", "uk"), ("oslo", "no"),
            ("istanbul", "tr"), ("chicago", "us"), ("singapur", "sg"),
        )
    ),
    "temperature_sensitive(pharma_cold)",
    "temperature_sensitive(food_chilled)",
    "gdp_regulated(pharma_cold)",
    "dangerous_good(hazardous)",
    "dangerous_good(lithium_batteries)",
)  # fmt: skip


def build_dach_kb() -> KnowledgeBase:
    """Knowledge base preloaded with the DACH logistics compliance rule base."""
    kb = KnowledgeBase()
    for name, rule in DACH_COMPLIANCE_RULES:
        kb.tell(rule, name=name)
    kb.tell_many(DACH_BASE_FACTS)
    return kb


def check_compliance(kb: KnowledgeBase, entity: str) -> ComplianceReport:
    """Closed-world check: every provable ``requires(entity, R)`` needs ``satisfied(entity, R)``."""
    requirements = kb.ask(Atom("requires", (Const(entity), Var("R"))))
    checks: list[RequirementCheck] = []
    for bindings, req_proof in requirements.answers:
        req = bindings["R"]
        sat = kb.prove(Atom("satisfied", (Const(entity), Const(req))))
        checks.append(
            RequirementCheck(
                requirement=req,
                satisfied=sat is not None,
                required_because=req_proof.to_model(),
                satisfied_because=sat.to_model() if sat else None,
            )
        )
    return ComplianceReport(
        entity=entity,
        compliant=all(c.satisfied for c in checks),
        requirements=checks,
        derived_fact_count=len(kb.forward_chain()),
    )
