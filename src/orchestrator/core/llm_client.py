"""LLM client abstraction.

* :class:`LLMClient` - the protocol the orchestrator depends on.
* :class:`DeterministicLLMClient` - offline, zero-cost stand-in. Its ``extract``
  method is a rule-based bilingual semantic parser that emits the same
  :class:`ExtractionResult` frame a real model is prompted to produce, so the
  full pipeline (and its tests and benchmarks) runs without network access. Its
  ``baseline_answer`` method simulates a *pure LLM* answering directly, with the
  failure modes observed in production: no multi-hop rule chaining, modal
  requirements read as facts, "approval requested" read as "approved",
  single-hop temporal checks and tool chains in mention order.
* :class:`OpenAICompatibleLLMClient` - real backend for OpenAI, Azure OpenAI,
  vLLM or Ollama (anything exposing ``/chat/completions``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from orchestrator.core.config import LLMSettings
from orchestrator.core.schemas import (
    AllenSymbol,
    ComplexityFeatures,
    ExtractionResult,
    Fact,
    Language,
    TemporalConstraint,
    TemporalInterval,
    Tier,
)
from orchestrator.logic.allen_temporal import relation_between
from orchestrator.retrieval.tokenizer import BilingualTokenizer, fold
from orchestrator.routing.mdp_router import call_cost, price_usd


class LLMResponse(BaseModel):
    """Completion plus accounting."""

    text: str
    tier: Tier
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


class ExtractionError(RuntimeError):
    """The model returned output that does not validate against the schema."""


class LLMClient(Protocol):
    """What the orchestrator needs from a language model."""

    def complete(self, prompt: str, *, tier: Tier, system: str | None = None) -> LLMResponse:
        """Free-text completion."""
        ...

    def extract(self, query: str, *, tier: Tier, context: Sequence[str] = ()) -> ExtractionResult:
        """Structured semantic frame for ``query`` (validated)."""
        ...


EXTRACTION_SYSTEM_PROMPT = (
    "You are a semantic parser for DACH logistics compliance. Return ONLY JSON that "
    "validates against the given JSON schema. Facts are ground atoms with lower-case "
    "snake_case constants. Do not infer obligations; only state what the text asserts. "
    "A requirement ('must be GDP-certified') is NOT a fact. A requested approval is NOT "
    "an approval. Times are hours from day 0, 00:00."
)


# =========================================================================== lexicon

_CITY_SURFACE: dict[str, str] = {
    "hamburg": "hamburg", "bremen": "bremen", "frankfurt": "frankfurt", "stuttgart": "stuttgart",
    "koeln": "koeln", "cologne": "koeln", "leipzig": "leipzig", "duisburg": "duisburg",
    "nuernberg": "nuernberg", "nuremberg": "nuernberg", "wien": "wien", "vienna": "wien",
    "linz": "linz", "graz": "graz", "salzburg": "salzburg", "zuerich": "zuerich",
    "zurich": "zuerich", "basel": "basel", "genf": "genf", "geneva": "genf", "bern": "bern",
    "rotterdam": "rotterdam", "mailand": "mailand", "milan": "mailand", "lyon": "lyon",
    "prag": "prag", "prague": "prag", "warschau": "warschau", "warsaw": "warschau",
    "dublin": "dublin", "london": "london", "oslo": "oslo", "istanbul": "istanbul",
    "chicago": "chicago", "singapur": "singapur", "singapore": "singapur",
}  # fmt: skip
_CITY_ALT = "|".join(sorted(_CITY_SURFACE, key=len, reverse=True))

_HOSTING_REGION: dict[str, str] = {
    "frankfurt": "de", "deutschland": "de", "germany": "de", "irland": "ie", "ireland": "ie",
    "dublin": "ie", "usa": "us", "us": "us", "vereinigten staaten": "us", "united states": "us",
    "virginia": "us", "oregon": "us", "chicago": "us", "singapur": "sg", "singapore": "sg",
    "zuerich": "ch", "zurich": "ch", "london": "uk", "wien": "at", "vienna": "at",
}  # fmt: skip
_REGION_ALT = "|".join(sorted((re.escape(k) for k in _HOSTING_REGION), key=len, reverse=True))

_NEGATION = re.compile(
    r"\b(nicht|kein|keine|keinen|keiner|keinem|ohne|fehlt|fehlen|fehlend\w*|not|no|without|"
    r"lacks?|lacking|missing|neither|nor|never|absent|abgelaufen|expired)\b|n't\b"
)
_MODAL = re.compile(
    r"\b(muss|muessen|must|should|soll|sollte|required|erforderlich|benoetigt|needs? to|has to|"
    r"have to|verlangt|requires?|vorgeschrieben)\b"
)
_PENDING = re.compile(
    r"\b(beantragt|angefragt|angefordert|requested|pending|ausstehend|awaiting|erbeten|"
    r"in pruefung|under review)\b"
)

_GOODS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pharma_cold", re.compile(r"impfstoff\w*|vaccine\w*|insulin|biologika|biologics|biopharma\w*|"
                               r"arzneimittel\w*|pharmaceutical\w*|pharmaware")),
    ("food_chilled", re.compile(r"tiefkuehl\w*|frozen food|chilled food|frischware|gekuehlte\w* lebensmittel|"
                                r"fresh produce|molkerei\w*|dairy|frischfleisch|fresh meat")),
    ("lithium_batteries", re.compile(r"lithium\w*|\bun ?348[01]\b|\bakku\w*")),
    ("hazardous", re.compile(r"gefahrgut\w*|hazardous|dangerous goods|entzuendbar\w*|flammable|"
                             r"\bun ?(?!348[01])\d{4}\b")),
    ("dual_use", re.compile(r"dual[- ]use|doppeltem verwendungszweck")),
)  # fmt: skip

_DOCS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("customs_declaration", re.compile(r"zollanmeldung|ausfuhranmeldung|einfuhranmeldung|customs declaration|"
                                       r"export declaration|import declaration")),
    ("temperature_log", re.compile(r"temperaturprotokoll\w*|temperature log\w*|temperaturaufzeichnung\w*|"
                                   r"data[- ]logger[- ]report")),
    ("export_license", re.compile(r"ausfuhrgenehmigung|exportgenehmigung|export licen[cs]e")),
)  # fmt: skip

_CARRIER_RE = re.compile(
    r"(?i:carrier|spediteur|frachtfuehrer|frachtführer|haulier|transporteur)\s+([A-ZÄÖÜ][\wÄÖÜäöüß-]+)"
)
_CARRIER_ATTR: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("certified", "gdp", re.compile(r"\bgdp\b|gdp-")),
    ("certified", "adr", re.compile(r"\badr\b|adr-")),
    ("provides", "live_telemetry", re.compile(r"live[- ]?telemetr\w*|echtzeit-?temperatur\w*|"
                                              r"echtzeit-telemetrie|real-time temperature")),
)  # fmt: skip

_AMOUNT_RE = re.compile(
    r"(?:€|eur)\s?(\d[\d.,\s]*\d|\d)|(\d[\d.,]*\d|\d)\s?(?:€|eur\b|euro)", re.IGNORECASE
)
_AMOUNT_CONTEXT = re.compile(
    r"rechnung|gutschrift|auftrag|order|invoice|credit note|warenwert|value|wert|betrag|amount|"
    r"volumen|frachtkosten|freight"
)
_APPROVAL_VERB = re.compile(
    r"freigegeben|freigabe erteilt|genehmigt|approved|signed off|abgezeichnet|zugestimmt|"
    r"freigabe (?:durch|von|liegt)|freigabe der|approval (?:from|by|granted|is)"
)
_PERSONAL_DATA = re.compile(
    r"personenbezogen\w*|personal data|empfaengerdaten|consignee data|kundendaten|\bpii\b|"
    r"customer data"
)
_HOSTING = re.compile(
    rf"(?:gehostet|hosted|gespeichert|stored|rechenzentr\w*|data cent(?:er|re)s?|cloud-region|"
    rf"region|hosting|verarbeitet|processed)\b[^.;]*?\b(?:in|im|at|auf)\s+(?:den |der |dem |the )?"
    rf"({_REGION_ALT})\b"
)
_CUSTOMS_HOLD = re.compile(
    r"zollsperre|customs hold|zollhold|held by customs|vom zoll zurueckgehalten|zoll haelt"
)
_CUSTOMS_UNKNOWN = re.compile(
    r"zollstatus[^.;]*(?:unbekannt|unklar|offen)|customs status[^.;]*(?:unknown|unclear)|"
    r"(?:unklar|unknown|unbekannt|not known)[^.;]*(?:zollsperre|customs hold|zoll)"
)
_FIRMWARE_UNKNOWN = re.compile(
    r"firmware[^.;]*(?:unbekannt|unklar|unknown|unclear|not known)|"
    r"(?:unklar|unknown|unbekannt|unclear|nobody knows|not known|weiss niemand|ungewiss)[^.;]*firmware"
)
_FIRMWARE_OUTDATED = re.compile(
    r"firmware[^.;]*(?:veraltet|outdated|update|aktualisier)|(?:veraltet|outdated)[^.;]*firmware"
)

_TOOL_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("InspectCustomsStatus", re.compile(r"zollstatus (?:pruefen|abfragen)|check (?:the )?customs status|statusabfrage")),
    ("FetchCustomsDocs", re.compile(r"zollunterlagen|customs documents|customs docs")),
    ("FileCustomsClearance", re.compile(r"zollabfertigung beantragen|verzollung|file (?:the )?(?:customs )?clearance|"
                                        r"abfertigung beantragen|clearance request")),
    ("ReleaseCustomsHold", re.compile(r"zollsperre (?:aufheben|loesen|aufloesen)|release (?:the )?(?:customs )?hold")),
    ("CorrectInvoice", re.compile(r"rechnung (?:korrigieren|berichtigen)|rechnungskorrektur|correct (?:the )?invoice|"
                                  r"invoice correction")),
    ("IssueCreditNote", re.compile(r"gutschrift|credit note")),
    ("ApplyFirmwareUpdate", re.compile(r"firmware")),
    ("ValidateColdChainSensor", re.compile(r"sensor (?:validieren|pruefen|kalibrieren)|validate (?:the )?sensor|"
                                           r"sensorvalidierung|sensor validation|sensor neu validieren|"
                                           r"re-?validate (?:the )?sensor|sensor (?:must be|is to be|to be) validated|"
                                           r"sensor[^.;]{0,20} validiert")),
    ("ReserveBackupCarrier", re.compile(r"backup[- ]carrier|ersatzspediteur|ausweichspediteur|reserve (?:a )?carrier|"
                                        r"ersatz-carrier")),
    ("LockDockSlot", re.compile(r"rampenslot|dock slot|rampe (?:reservieren|blocken|sperren)|lock (?:the )?dock")),
    ("NotifyWarehouse", re.compile(r"lager (?:informieren|benachrichtigen)|notify (?:the )?warehouse|"
                                   r"warehouse notification|lagerbenachrichtigung")),
    ("DispatchShipment", re.compile(r"\bversenden\b|versand freigeben|\bdispatch\w*|abfahrt freigeben")),
    ("EscalateToComplianceOfficer", re.compile(r"compliance-beauftragt\w*|compliance officer")),
)  # fmt: skip

_TASK_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SettleInvoiceDispute", re.compile(r"(?=.*(?:gutschrift|credit note))(?=.*(?:rechnung\w* (?:korrig|berichtig)|"
                                        r"rechnungskorrektur|correct\w* the invoice|invoice correction))", re.S)),
    ("RerouteColdChainShipment", re.compile(r"umleit\w*|umgeleitet|reroute\w*|rerouting|backup[- ]carrier|"
                                            r"ersatzspediteur|ausweichspediteur|ersatz-carrier")),
    ("UpdateAndValidateSensor", re.compile(r"(?=.*(?:firmware[- ]update|update (?:the )?firmware|firmware einspielen|"
                                           r"firmware aktualisieren|roll out (?:the )?(?:sensor )?firmware))(?=.*sensor)",
                                           re.S)),
    ("ResolveCustomsHold", re.compile(r"zollsperre|customs hold|zollstatus|customs status|zollabfertigung beantragen|"
                                      r"file (?:the )?customs clearance")),
    ("PrepareColdChain", re.compile(r"sensor[^.;]{0,40}(?:validier|validat|kalibr)|(?:validier|validat)\w*[^.;]{0,20}sensor")),
    ("SecureCapacity", re.compile(r"rampenslot (?:sperren|buchen|reservieren)|lock (?:a |the )?dock slot")),
)  # fmt: skip

_EVENTS: dict[str, tuple[str, ...]] = {
    "delivery_window": ("lieferfenster", "anlieferfenster", "zustellfenster", "delivery window"),
    "dock_slot": ("rampenslot", "dock slot", "entladeslot"),
    "unloading": ("entladung", "unloading"),
    "customs_inspection": ("zollinspektion", "zollbeschau", "zollkontrolle", "customs inspection"),
    "transit": ("transitzeit", "transit"),
    "loading": ("verladung", "beladung", "loading"),
    "pickup": ("abholung", "pick-up", "pickup"),
    "maintenance_window": ("wartungsfenster", "maintenance window"),
    "sensor_calibration": ("sensorkalibrierung", "sensor calibration"),
    "cooling_release": ("kuehlfreigabe", "cold-chain release", "cold chain release"),
    "sla_window": ("sla-fenster", "sla window", "servicefenster", "service window"),
    "handover": ("uebergabe", "handover"),
}
_EVENT_SURFACE = sorted(
    ((surface, name) for name, forms in _EVENTS.items() for surface in forms),
    key=lambda sn: -len(sn[0]),
)
_TIME_RANGE = re.compile(
    r"(\d{1,2})[:.](\d{2})\s*(?:uhr|h)?\s*(?:bis|to|until|und|and|-|–)\s*(\d{1,2})[:.](\d{2})"
)
_DAY = re.compile(r"\b(?:tag|day)\s+(\d)\b")
_WEEKDAYS = {
    "montag": 0, "monday": 0, "dienstag": 1, "tuesday": 1, "mittwoch": 2, "wednesday": 2,
    "donnerstag": 3, "thursday": 3, "freitag": 4, "friday": 4,
}  # fmt: skip
_WEEKDAY_RE = re.compile(r"\b(" + "|".join(_WEEKDAYS) + r")\b")

_BEFORE: tuple[AllenSymbol, ...] = ("<", "m")
_AFTER: tuple[AllenSymbol, ...] = (">", "mi")
_WITHIN: tuple[AllenSymbol, ...] = ("d", "s", "f", "=")
_DISJOINT: tuple[AllenSymbol, ...] = ("<", ">", "m", "mi")
_OVERLAP_ANY: tuple[AllenSymbol, ...] = ("o", "oi", "s", "si", "d", "di", "f", "fi", "=")
_CONTAINS: tuple[AllenSymbol, ...] = ("di", "si", "fi", "=")

# Order matters: more specific phrases first.
_REL_CUES: tuple[tuple[re.Pattern[str], tuple[AllenSymbol, ...]], ...] = (
    (re.compile(r"unmittelbar nach|direkt nach|immediately after|directly after|nahtlos an|seamlessly after"),
     ("mi",)),
    (re.compile(r"unmittelbar vor|direkt vor|immediately before|directly before"), ("m",)),
    (re.compile(r"ueberschneid\w*|ueberlapp\w*|overlap\w*"), _OVERLAP_ANY),
    (re.compile(r"vollstaendig innerhalb|innerhalb|waehrend|within|during|inside|entirely in"), _WITHIN),
    (re.compile(r"umfasst|umschliesst|covers|contains|encloses"), _CONTAINS),
    (re.compile(r"\bvor\b|\bbefore\b|prior to|\bbevor\b"), _BEFORE),
    (re.compile(r"\bnach\b|\bafter\b|following|\bnachdem\b"), _AFTER),
)  # fmt: skip


# =========================================================================== helpers


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


def _clauses(sentence: str) -> list[str]:
    parts = re.split(r",|\s+(?:but|aber|jedoch|however|whereas|wohingegen|while)\s+", sentence)
    return [p.strip() for p in parts if p.strip()]


def _parse_amount(raw: str) -> float | None:
    s = raw.replace(" ", "")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        return float(re.sub(r"[.,]", "", s))
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+[.,]\d{1,2}", s):
        return float(re.sub(r"[.,]", "", s[:-3])) + float("0." + s[-2:].lstrip(".,"))
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def detect_language(text: str) -> Language:
    """Cheap DE/EN detector based on function words and umlauts."""
    low = f" {text.lower()} "
    de = sum(
        low.count(w)
        for w in (" der ", " die ", " das ", " und ", " nicht ", " ist ", " mit ", " für ")
    )
    de += sum(low.count(c) for c in "äöüß")
    en = sum(
        low.count(w)
        for w in (" the ", " and ", " is ", " not ", " with ", " for ", " must ", " of ")
    )
    return "de" if de >= en else "en"


_SHIPMENT_ID = re.compile(r"\b(?:SH|SND|LS|PO)[- ]?(\d{1,6})\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"(?:welche|welcher|welches|was|wann|wie|wo|ab welchem|greift|gilt|darf|duerfen|muss|ersetzt|"
    r"which|what|when|how|where|does|do|is|are|can|may|must)\b"
)


def _entity(text: str) -> str:
    m = _SHIPMENT_ID.search(text)
    return f"sh_{m.group(1)}" if m else "sh_1"


def _carrier_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", fold(name).replace("-", "_"))


@dataclass
class SemanticExtractor:
    """Rule-based bilingual parser producing :class:`ExtractionResult` frames."""

    tokenizer: BilingualTokenizer = field(default_factory=BilingualTokenizer)

    def extract(self, text: str) -> ExtractionResult:
        """Parse ``text`` into facts, intervals, constraints, goal and unknowns."""
        entity = _entity(text)
        facts: dict[tuple[str, tuple[str, ...]], Fact] = {}

        def add(pred: str, *args: str) -> None:
            facts.setdefault((pred, args), Fact(predicate=pred, args=list(args)))

        last_carrier: str | None = None
        categories: set[str] = set()
        for sentence in _sentences(text):
            for clause in _clauses(sentence):
                low = fold(clause)
                negated = bool(_NEGATION.search(low))
                modal = bool(_MODAL.search(low))
                for m in re.finditer(rf"\b(?:von|from|ab)\s+({_CITY_ALT})\b", low):
                    add("origin_city", entity, _CITY_SURFACE[m.group(1)])
                    categories.add("route")
                for m in re.finditer(
                    rf"\b(?:nach|to|in die|into|destination)\s+({_CITY_ALT})\b", low
                ):
                    add("destination_city", entity, _CITY_SURFACE[m.group(1)])
                    categories.add("route")
                if not negated:
                    for goods, pat in _GOODS:
                        if pat.search(low):
                            add("carries", entity, goods)
                            categories.add("goods")
                carriers = [_carrier_slug(m.group(1)) for m in _CARRIER_RE.finditer(clause)]
                for c in carriers:
                    add("booked_with", entity, c)
                    categories.add("carrier")
                target = carriers[-1] if carriers else last_carrier
                if target and not negated and not modal:
                    for pred, value, pat in _CARRIER_ATTR:
                        if pat.search(low):
                            add(pred, target, value)
                            categories.add("carrier_attr")
                if carriers:
                    last_carrier = carriers[-1]
                if not negated and not modal:
                    for doc, pat in _DOCS:
                        if pat.search(low):
                            add("has_doc", entity, doc)
                            categories.add("docs")
                if _AMOUNT_CONTEXT.search(low):
                    for m in _AMOUNT_RE.finditer(clause):
                        amount = _parse_amount(m.group(1) or m.group(2))
                        if amount is not None and amount >= 10_000:
                            add("high_value", entity)
                            categories.add("value")
                if _APPROVAL_VERB.search(low) and not negated and not _PENDING.search(low):
                    if re.search(r"finanz\w*|finance|cfo|controlling|treasury", low):
                        add("approved_by", entity, "finance")
                        categories.add("approval")
                    if "compliance" in low:
                        add("approved_by", entity, "compliance")
                        categories.add("approval")
                if _PERSONAL_DATA.search(low) and not negated:
                    add("processes_personal_data", entity)
                    categories.add("data")
                for m in _HOSTING.finditer(low):
                    add("data_hosted_in", entity, _HOSTING_REGION[m.group(1)])
                    categories.add("data")
                if _CUSTOMS_HOLD.search(low) and not negated and not _CUSTOMS_UNKNOWN.search(low):
                    add("on_customs_hold", entity)
                if (
                    _FIRMWARE_OUTDATED.search(low)
                    and not _FIRMWARE_UNKNOWN.search(low)
                    and not re.search(r"aktuell|current|up to date|up-to-date", low)
                ):
                    add("firmware_outdated", entity)

        low_text = fold(text)
        unknown: list[str] = []
        if _CUSTOMS_UNKNOWN.search(low_text):
            unknown.append("customs_hold")
            facts.pop(("on_customs_hold", (entity,)), None)
        if _FIRMWARE_UNKNOWN.search(low_text):
            unknown.append("firmware_outdated")
            facts.pop(("firmware_outdated", (entity,)), None)

        intervals, constraints = self._temporal(text)
        tools = sorted(
            ((m.start(), name) for name, pat in _TOOL_CUES for m in [pat.search(low_text)] if m),
        )
        goal = next((task for task, pat in _TASK_CUES if pat.search(low_text)), None)
        has_reference = _SHIPMENT_ID.search(text) is not None
        is_question = text.strip().endswith("?") or bool(_QUESTION_START.match(low_text.strip()))
        return ExtractionResult(
            entity=entity,
            language=detect_language(text),
            intent="question" if is_question and not has_reference and goal is None else "case",
            facts=list(facts.values()),
            intervals=intervals,
            constraints=constraints,
            goal_task=goal,
            unknown_fluents=unknown,
            mentioned_tools=[name for _, name in tools],
            complexity=ComplexityFeatures(
                token_length=len(self.tokenizer.raw_tokens(text)),
                logical_depth=len(categories),
                temporal_constraints=len(constraints),
                compound_density=round(min(1.0, self.tokenizer.compound_density(text)), 4),
            ),
        )

    # ------------------------------------------------------------------ temporal
    @staticmethod
    def _events_in(low: str) -> list[tuple[int, str]]:
        found: list[tuple[int, str]] = []
        taken: list[tuple[int, int]] = []
        for surface, name in _EVENT_SURFACE:
            for m in re.finditer(re.escape(surface), low):
                if any(a <= m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                found.append((m.start(), name))
        return sorted(found)

    @staticmethod
    def _relation_cues(low: str) -> list[tuple[int, tuple[AllenSymbol, ...]]]:
        """All relation keywords in a sentence; specific phrases shadow generic ones."""
        taken: list[tuple[int, int]] = []
        found: list[tuple[int, tuple[AllenSymbol, ...]]] = []
        for pat, rels in _REL_CUES:
            for m in pat.finditer(low):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                found.append((m.start(), rels))
        return sorted(found)

    def _temporal(self, text: str) -> tuple[list[TemporalInterval], list[TemporalConstraint]]:
        intervals: dict[str, TemporalInterval] = {}
        constraints: list[TemporalConstraint] = []
        for sentence in _sentences(text):
            low = fold(sentence)
            events = self._events_in(low)
            if not events:
                continue
            day_m = _DAY.search(low)
            wd_m = _WEEKDAY_RE.search(low)
            if day_m:
                offset = 24.0 * (int(day_m.group(1)) - 1)
            elif wd_m:
                offset = 24.0 * _WEEKDAYS[wd_m.group(1)]
            else:
                offset = 0.0
            for tm in _TIME_RANGE.finditer(low):
                preceding = [e for e in events if e[0] < tm.start()]
                pos_name = preceding[-1] if preceding else events[0]
                start = offset + int(tm.group(1)) + int(tm.group(2)) / 60
                end = offset + int(tm.group(3)) + int(tm.group(4)) / 60
                if end <= start:
                    end += 24.0  # crosses midnight
                intervals.setdefault(
                    pos_name[1], TemporalInterval(name=pos_name[1], start=start, end=end)
                )
            distinct = list(dict.fromkeys(name for _, name in events))
            if len(distinct) < 2:
                continue
            negated = bool(_NEGATION.search(low))
            for kw_start, rels in self._relation_cues(low):
                before_kw = [e for e in events if e[0] < kw_start]
                after_kw = [e for e in events if e[0] > kw_start]
                before_names = list(dict.fromkeys(n for _, n in before_kw))
                after_names = list(dict.fromkeys(n for _, n in after_kw))
                if before_kw and after_kw:
                    subj, obj = before_kw[-1][1], after_kw[0][1]
                elif len(after_names) >= 2:
                    # "Vor der Entladung muss die Inspektion ..." -> keyword governs first event.
                    obj, subj = after_names[0], after_names[1]
                elif len(before_names) >= 2:
                    # Verb-final German: "A darf sich nicht mit B ueberschneiden".
                    subj, obj = before_names[0], before_names[1]
                else:
                    continue
                if subj == obj:
                    continue
                relset = _DISJOINT if rels is _OVERLAP_ANY and negated else rels
                constraints.append(
                    TemporalConstraint(
                        source=subj,
                        target=obj,
                        relations=list(relset),
                        label=f"SLA: {sentence.strip()[:120]}",
                    )
                )
        return list(intervals.values()), constraints


# =========================================================================== baseline


@dataclass(frozen=True)
class BaselineAnswer:
    """Direct single-pass answer of a pure LLM (no symbolic verification)."""

    compliant: bool
    temporal_consistent: bool
    plan: list[str]
    rationale: str


_REQ_TERMS = re.compile(
    r"zoll|customs|gdp|adr|temperatur|temperature|freigabe|approv|daten|data|genehmigung|licen[cs]e|"
    r"zertifi|certif|protokoll|log\b"
)


def simulate_pure_llm(text: str, extractor: SemanticExtractor | None = None) -> BaselineAnswer:
    """Simulate a frontier model answering directly from the prompt.

    Failure modes reproduced deliberately (each is a documented production issue):
    only *explicit* negative statements about a requirement are noticed (no
    multi-hop obligations such as "Zürich is outside the EU customs union"),
    modal phrases and pending approvals are read as satisfied, temporal checks
    look only at single constraints between two concrete intervals, and tools are
    chained in the order they are mentioned.
    """
    ex = extractor or SemanticExtractor()
    frame = ex.extract(text)
    violations: list[str] = []
    for sentence in _sentences(text):
        for clause in _clauses(sentence):
            low = fold(clause)
            if _REQ_TERMS.search(low) and _NEGATION.search(low) and not _MODAL.search(low):
                violations.append(clause)
    times = {iv.name: (iv.start, iv.end) for iv in frame.intervals}
    temporal_ok = True
    for c in frame.constraints:
        if (
            c.source in times
            and c.target in times
            and relation_between(times[c.source], times[c.target]) not in c.relations
        ):
            temporal_ok = False
    if re.search(r"widerspruch|konflikt|conflict|contradict|unmoeglich|impossible", fold(text)):
        temporal_ok = False
    rationale = (
        f"Detected explicit issues: {violations}"
        if violations
        else "No explicit compliance issue stated."
    )
    return BaselineAnswer(not violations, temporal_ok, list(frame.mentioned_tools), rationale)


# =========================================================================== clients


@dataclass
class DeterministicLLMClient:
    """Offline client: rule-based extraction with simulated per-tier token accounting."""

    extractor: SemanticExtractor = field(default_factory=SemanticExtractor)
    model_names: dict[Tier, str] = field(
        default_factory=lambda: {
            "small_local": "deterministic-8b-sim",
            "mid_tier": "deterministic-mid-sim",
            "frontier_reasoning": "deterministic-frontier-sim",
        }
    )

    def complete(self, prompt: str, *, tier: Tier, system: str | None = None) -> LLMResponse:
        """Return the extraction frame as JSON text (the structured-output contract)."""
        frame = self.extractor.extract(prompt)
        tokens = len(self.extractor.tokenizer.raw_tokens(prompt))
        usd, t_in, t_out = call_cost(tier, tokens)
        return LLMResponse(
            text=frame.model_dump_json(),
            tier=tier,
            model=self.model_names[tier],
            tokens_in=t_in,
            tokens_out=t_out,
            cost_usd=usd,
        )

    def extract(self, query: str, *, tier: Tier, context: Sequence[str] = ()) -> ExtractionResult:
        """Validated extraction frame (context is accepted for interface parity)."""
        return ExtractionResult.model_validate_json(self.complete(query, tier=tier).text)


class OpenAICompatibleLLMClient:
    """Client for any OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, settings: LLMSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.settings = settings
        headers = {"Content-Type": "application/json"}
        key = settings.api_key.get_secret_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
            headers["api-key"] = key  # Azure OpenAI header; ignored elsewhere
        self._http = httpx.Client(
            base_url=settings.base_url.rstrip("/"),
            headers=headers,
            timeout=settings.timeout_s,
            transport=transport,
        )
        self._models: dict[Tier, str] = {
            "small_local": settings.model_small_local,
            "mid_tier": settings.model_mid_tier,
            "frontier_reasoning": settings.model_frontier,
        }

    def complete(self, prompt: str, *, tier: Tier, system: str | None = None) -> LLMResponse:
        """Single chat completion."""
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload = {"model": self._models[tier], "messages": messages, "temperature": 0}
        resp = self._http.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        t_in = int(usage.get("prompt_tokens", 0))
        t_out = int(usage.get("completion_tokens", 0))
        usd = price_usd(tier, t_in, t_out)
        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            tier=tier,
            model=self._models[tier],
            tokens_in=t_in,
            tokens_out=t_out,
            cost_usd=usd,
        )

    def extract(self, query: str, *, tier: Tier, context: Sequence[str] = ()) -> ExtractionResult:
        """Prompt for schema-conformant JSON and validate it with Pydantic."""
        schema = json.dumps(ExtractionResult.model_json_schema())
        ctx = "\n\n".join(context)
        prompt = f"JSON schema:\n{schema}\n\nPolicy context:\n{ctx}\n\nRequest:\n{query}\n\nJSON:"
        text = self.complete(prompt, tier=tier, system=EXTRACTION_SYSTEM_PROMPT).text
        match = re.search(r"\{.*\}", text, re.S)
        try:
            return ExtractionResult.model_validate_json(match.group(0) if match else text)
        except ValidationError as exc:
            raise ExtractionError(f"model output failed schema validation: {exc}") from exc

    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._http.close()


def build_llm_client(settings: LLMSettings) -> LLMClient:
    """Factory selecting the backend from configuration."""
    if settings.provider == "openai_compatible":
        return OpenAICompatibleLLMClient(settings)
    return DeterministicLLMClient()
