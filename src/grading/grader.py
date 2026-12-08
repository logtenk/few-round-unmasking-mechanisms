"""Trip itinerary grading with explicit dates and duplicate-safe evidence.

Structured dated stays describe complete intervals. Narrative arrival/presence
dates are constraints, not complete stays. Repeated identical dated flights and
stays are harmless; conflicting evidence is retained and rejected. The published
Dream metric remains unchanged. No model judge or reference-date imputation.
"""
import re
from vendor.dream_trip_metric import parse_response, compute_example_score

VERSION = 'natural-plan-trip-legacy-and-strict-v2'
DAY = re.compile(r'\bdays?\s*(\d+)\s*(?:(?:-|to\b|through\b)\s*(?:days?\s*)?(\d+))?', re.I)
HEADER = re.compile(r'^\s*(?:[-*•]\s*|\d+[.)]\s*)?days?\s*\d+[^:]*:', re.I)


def score(row, response):
    cities = row['cities'].split('**')
    durations = list(map(int, row['durations'].split('**')))
    expected = list(zip(cities, durations))
    legacy_plan = parse_response(response)
    legacy = bool(compute_example_score(row['cities'], row['durations'], legacy_plan))
    text = response.replace('–', '-').replace('—', '-').replace('**', '').replace('`', '')
    names = '|'.join(re.escape(c) for c in sorted(cities, key=len, reverse=True))
    canonical = {c.casefold(): c for c in cities}
    edge = re.compile(r'\bfrom\s+(' + names + r')\s+(?:back\s+)?to\s+(' + names + r')\b', re.I)
    city = re.compile(r'\b(' + names + r')\b', re.I)
    flights, stays, presence, arrivals, departures, claims, errors = [], [], [], [], [], [], []
    for line in text.splitlines():
        dates = list(DAY.finditer(line))
        mentions = list(dict.fromkeys(canonical[m.casefold()] for m in city.findall(line)))
        # Duration claims do not turn an arrival date into a one-day visit.
        if len(mentions) == 1:
            for d in re.findall(r'\bfor\s+(\d+)\s+days?\b', line, re.I):
                claims.append((mentions[0], int(d)))
        if not dates:
            continue
        flight = edge.search(line)
        if flight:
            # The flight date precedes any subsequent description of a stay.
            when = dates[0]
            a, b = int(when[1]), int(when[2] or when[1])
            if a != b:
                errors.append('Flight has a date range')
            flights.append((a, canonical[flight[1].casefold()], canonical[flight[2].casefold()]))
            continue
        if len(mentions) != 1:
            if HEADER.match(line):
                errors.append('Dated itinerary entry has no unambiguous city')
            continue
        c = mentions[0]
        if HEADER.match(line):
            when = dates[0]
            a, b = int(when[1]), int(when[2] or when[1])
            # "Day 1: Arrive ... stay for 3 days" supplies start and duration.
            duration = re.search(r'\bfor\s+(\d+)\s+days?\b', line, re.I)
            if when[2] is None and duration:
                b = a + int(duration[1]) - 1
            stays.append((c, a, b))
        else:
            ranges = [d for d in dates if d[2] is not None]
            # A presence requirement is not a complete visit interval.
            stay_statement = bool(re.search(r'\b(?:stay|stayed|staying|visit|visiting)\b', line, re.I))
            required_presence = bool(re.search(r'\b(?:must|required|requirement|every day)\b', line, re.I))
            for d in ranges:
                (stays if stay_statement and not required_presence else presence).append((c, int(d[1]), int(d[2])))
            for d in dates:
                if d[2] is None:
                    if re.search(r'\barriv\w*\b', line, re.I):
                        arrivals.append((c, int(d[1])))
                    elif re.search(r'\b(?:depart\w*|leave|leaving)\b', line, re.I):
                        departures.append((c, int(d[1])))
                    else:
                        presence.append((c, int(d[1]), int(d[1])))

    # Sort dated facts, not their order of mention in a repeated explanation.
    flights = sorted(set(flights))
    stays = sorted(set(stays), key=lambda s: (s[1], s[2], s[0]))
    expected_stays, start = [], 1
    for c, duration in expected:
        expected_stays.append((c, start, start + duration - 1))
        start += duration - 1
    total_days = expected_stays[-1][2]
    parsed = []
    if flights:
        for previous, current in zip(flights, flights[1:]):
            if previous[2] != current[1] or previous[0] > current[0]:
                errors.append('Flight chain or date order is inconsistent')
        order = [flights[0][1]] + [f[2] for f in flights]
        # The final day must come from an explicit stay in the last city.
        end = max((b for c, _, b in stays if c == order[-1]), default=None)
        if end is None:
            errors.append('Missing dated final stay')
        else:
            boundaries = [1] + [f[0] for f in flights] + [end]
            parsed = [(c, boundaries[i + 1] - boundaries[i] + 1) for i, c in enumerate(order)]
    elif stays:
        parsed = [(c, b - a + 1) for c, a, b in stays]
        if stays[0][1] != 1:
            errors.append('Itinerary does not start on day 1')
        if any(left[2] != right[1] for left, right in zip(stays, stays[1:])):
            errors.append('Adjacent stays do not share their flight day')
    else:
        errors.append('No complete dated itinerary could be parsed')
    expected_by_city = {c: (a, b) for c, a, b in expected_stays}
    if any(stay not in expected_stays for stay in stays):
        errors.append('A dated stay contradicts the reference itinerary')
    if any(not (expected_by_city[c][0] <= a <= b <= expected_by_city[c][1]) for c, a, b in presence):
        errors.append('A presence date contradicts the reference itinerary')
    if any(d != expected_by_city[c][0] for c, d in arrivals):
        errors.append('An arrival date contradicts the reference itinerary')
    if any(d != expected_by_city[c][1] for c, d in departures):
        errors.append('A departure date contradicts the reference itinerary')
    if any(d != dict(expected)[c] for c, d in claims):
        errors.append('A stated stay duration contradicts the reference itinerary')
    headers = re.findall(r'European cities for (\d+) days', text, re.I)
    if any(int(h) != total_days for h in headers):
        errors.append('Total duration contradicts reference')
    if parsed and parsed != expected:
        errors.append('Parsed itinerary does not match the reference city order and durations')
    errors = list(dict.fromkeys(errors))
    return dict(valid=True, correct=parsed == expected and not errors, legacy_correct=legacy,
                parsed_plan=parsed, legacy_parsed_plan=legacy_plan, expected_plan=expected,
                errors=errors, parse_success=bool(parsed), grader=VERSION,
                evidence=dict(flights=flights, stays=stays, presence=sorted(set(presence)),
                              arrivals=sorted(set(arrivals)), departures=sorted(set(departures)),
                              durations=sorted(set(claims))))
