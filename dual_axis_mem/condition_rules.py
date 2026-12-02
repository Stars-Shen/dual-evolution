"""Surface forms for stated prerequisites, shared by writing and retrieval."""
import re

_SUBORDINATE = re.compile(r'\b(if|once|unless|until|when)\s+([^,;.!?]+)', re.I)
_ELIGIBILITY = re.compile(r'\b(?:eligible|qualif(?:y|ies|ied))\s+(?:for|after|with|upon)\s+([^,;.!?]+)', re.I)
_OTHERWISE = re.compile(r'([^.;!?]+)[,;]\s*otherwise\b', re.I)
_MODAL = re.compile(r"\b(?:can|cannot|may|must|will|would|only|always|usually|whenever)\b", re.I)


def prerequisite(statement: str) -> str:
    """Return only an explicit antecedent. Exclude frequency and retrospective 'when'."""
    for match in _SUBORDINATE.finditer(statement):
        marker, clause = match.groups()
        if marker.lower() == 'when' and not _MODAL.search(statement):
            continue
        if marker.lower() == 'once' and re.match(r'(?:a|per|every)\s+\w+\s*$', clause, re.I):
            continue
        clause = re.split(r'\s+then\s+', clause, maxsplit=1, flags=re.I)[0].strip()
        if len(clause.split()) >= 2:
            return clause
    match = _OTHERWISE.search(statement) or _ELIGIBILITY.search(statement)
    return match.group(1).strip() if match else ''
