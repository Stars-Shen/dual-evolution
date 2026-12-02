"""Surface forms for stated prerequisites, shared by writing and retrieval."""
import re

_SUBORDINATE = re.compile(
    r'\b(if|once|unless|until|when|provided(?:\s+that)?|as\s+long\s+as)\s+([^,;.!?]+)',
    re.I,
)
_ELIGIBILITY = re.compile(
    r'\b(?:eligible|qualif(?:y|ies|ied))\s+(?:for|after|with|upon)\s+([^,;.!?]+)',
    re.I,
)
_RECIPIENT_CLAUSE = re.compile(
    r'\b(?:offer(?:s|ed)?|available|open|reserved|eligib\w+|grant(?:s|ed)?)\b[^.;!?]*?\b(?:for|to)\s+'
    r'((?:[a-z-]+\s+){0,2}?(?:people|folks|couples|members|visitors|residents|anyone|those|users|'
    r'speakers|players|owners|drivers|applicants|participants|students|households|partners)\s+'
    r'(?:who|that|with)\s+[^,;.!?]+)',
    re.I,
)
_OTHERWISE = re.compile(r'([^.;!?]+)[,;]\s*otherwise\b', re.I)
_MODAL = re.compile(r"\b(?:can|cannot|may|must|will|would|only|always|usually|whenever)\b", re.I)
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')


def prerequisite(statement: str) -> str:
    """Return only an explicit antecedent. Exclude frequency and retrospective 'when'."""
    for sent in _SENT_SPLIT.split(statement.strip()):
        if not sent:
            continue
        for match in _SUBORDINATE.finditer(sent):
            marker, clause = match.groups()
            if marker.lower() == 'when' and not _MODAL.search(sent):
                continue
            if marker.lower() == 'once' and re.match(r'(?:a|per|every)\s+\w+\s*$', clause, re.I):
                continue
            clause = re.split(r'\s+then\s+', clause, maxsplit=1, flags=re.I)[0].strip()
            if len(clause.split()) >= 2:
                return clause
        match = _RECIPIENT_CLAUSE.search(sent) or _OTHERWISE.search(sent) or _ELIGIBILITY.search(sent)
        if match:
            return match.group(1).strip()
    return ''
