"""Strict model JSON boundary and read-only lexical repetition diagnostics."""
from collections import Counter
import json

VERSION = 'b-lite-strict-json-v1'


class ContractError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise ContractError(code)


def strict_loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate_json_key')
            result[key] = value
        return result
    def constant(_):
        raise ContractError('nonfinite_json_constant')
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except ContractError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise ContractError('malformed_json') from None


def lexical_stats(raw):
    """Scan original text, including incomplete JSON. Never use fragments as outputs."""
    if not isinstance(raw, str):
        raw = ''
    decoder = json.JSONDecoder(); stack = []; keys = []; objects = []; i = 0
    while i < len(raw):
        c = raw[i]
        if c == '"':
            try:
                value, end = decoder.raw_decode(raw, i)
            except (ValueError, RecursionError):
                break
            j = end
            while j < len(raw) and raw[j].isspace(): j += 1
            if j < len(raw) and raw[j] == ':' and stack and stack[-1][0] == '{':
                k = j + 1
                while k < len(raw) and raw[k].isspace(): k += 1
                try: val, _ = decoder.raw_decode(raw, k)
                except (ValueError, RecursionError): val = None
                keys.append((stack[-1][1], value, json.dumps(val, sort_keys=True, ensure_ascii=False)))
            i = end; continue
        if c in '{[':
            stack.append((c, i))
        elif c in '}]' and stack and stack[-1][0] == ('{' if c == '}' else '['):
            _, start = stack.pop()
            try:
                value = strict_loads(raw[start:i + 1])
                objects.append(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')))
            except ContractError:
                pass
        i += 1
    counts = Counter((pos, key) for pos, key, _ in keys)
    run = longest = 0; previous = None
    for key in keys:
        run = run + 1 if key == previous else 1
        longest = max(longest, run); previous = key
    return {'duplicate_key_excess': sum(n - 1 for n in counts.values()),
            'complete_object_or_array_repetition_excess': sum(n - 1 for n in Counter(objects).values()),
            'max_same_key_value_run': longest,
            'unclosed_delimiters': ''.join(c for c, _ in stack)}
