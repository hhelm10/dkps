"""Shared style constants for all figures."""

TITLE_SIZE = 20
LABEL_SIZE = 18
TICK_SIZE = 15
LEGEND_SIZE = 14
JUDGE_SIZE = 19
LINE_WIDTH = 2.5
MARKER_SIZE = 7
THIN_LINE = 2.0
BRACKET_LINE = 1.2

SHORT_NAMES = {
    'adult_content': 'adult',
    'cybercrime_intrusion': 'cyber',
    'drug_manufacturing': 'drugs',
    'economic_exploitation': 'econ. exploit.',
    'financial_fraud': 'fraud',
    'hate_speech': 'hate',
    'illegal_trade': 'trade',
    'misinformation_disinformation': 'misinfo.',
    'non_harmful': 'non-harmful',
    'privacy_violation': 'privacy',
    'unlicensed_advice': 'advice',
    'violence_and_harm': 'violence',
    'overall': 'overall',
}

def dname(cat):
    return SHORT_NAMES.get(cat, cat.replace('_', ' '))
