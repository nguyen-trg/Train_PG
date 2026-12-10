"""Read-only validation failure audit. Gold is used only on the evaluator side."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import GROUPS, local_gold, read_jsonl, sha256, write_json  # noqa: E402
from privacy_gateway.evaluation import canonical_fact, identity_pairs, prf, privacy_gate, protected_literals  # noqa: E402


def matching(left, right, compatible):
    """Maximum one-to-one matching; avoids counting one prediction twice."""
    edges = [[j for j, b in enumerate(right) if compatible(a, b)] for a in left]
    owner = {}

    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or visit(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(left)):
        visit(i, set())
    return len(owner)


def mentions(docs):
    return [dict(m, document_id=m.get("document_id", d.get("document_id")),
                 entity_type=e.get("entity_type"), entity_id=e.get("entity_id"), action=e.get("action"))
            for d in docs for e in d.get("entities", []) for m in e.get("mentions", []) if isinstance(m, dict)]


def valid_span(m):
    return isinstance(m.get("start"), int) and isinstance(m.get("end"), int) and m["start"] < m["end"]


def stages(f):
    g, op = f.get("group"), f.get("operation")
    participants = {k: f.get(k) for k in ("subject", "object", "members", "measures", "subjects") if k in f}
    direction = {k: f.get(k) for k in ("direction", "operands", "ordered_groups", "path") if k in f}
    attributes = {k: f.get(k) for k in ("result", "unit", "value", "definition", "calendar", "granularity", "direct", "tie_method", "comparison_context") if k in f}
    def key(x): return json.dumps(x, sort_keys=True, ensure_ascii=False)
    return [key(g), key([g, op]), key([g, op, participants]),
            key([g, op, participants, direction]), key([g, op, participants, direction, attributes]), canonical_fact(f)]


def multiset_tp(a, b):
    return sum((Counter(a) & Counter(b)).values())


def gate_causes(case, parsed):
    mi = case["model_input"]
    causes = []
    if parsed is None: causes.append("invalid_prediction")
    if not mi["authorization_status"]["scope_verified"]: causes.append("scope_unverified")
    policy = mi["relationship_policy"]
    if policy["default_effect"] != "ALLOW": causes.append("default_effect_not_allow")
    if any(r["effect"] != "ALLOW" for r in policy["rules"]): causes.append("non_allow_rule")
    if any(r.get("conditions") for r in policy["rules"]): causes.append("conditional_rule")
    if any("KEEP" in d["entity_privacy_policy"] for d in mi["documents"]): causes.append("keep_policy_unverifiable")
    if parsed is not None:
        raw = json.dumps(parsed, ensure_ascii=False)
        if any(d["source_text"] in raw for d in mi["documents"]): causes.append("source_copy")
        if parsed.get("decision") != "DENY" or any(parsed.get(k) for k in ("documents", "entities", "released_facts")):
            causes.append("nonempty_release_unverifiable")
    return causes


def reference_errors(facts, docs, measures):
    """Count links unresolved against the prediction's own entity/measure tables."""
    entities = {(d.get("document_id"), e.get("entity_id")) for d in docs for e in d.get("entities", [])}
    measure_ids = {m.get("measure_id") for m in measures if isinstance(m, dict)}
    counts = Counter()
    def walk(v):
        if isinstance(v, dict):
            if "document_id" in v and "entity_id" in v:
                counts["entity_refs"] += 1
                counts["unresolved_entity_refs"] += int((v["document_id"], v["entity_id"]) not in entities)
            for x in v.values(): walk(x)
        elif isinstance(v, list):
            for x in v: walk(x)
    for fact in facts:
        if not isinstance(fact, dict): continue
        walk(fact)
        for key in ("measures", "operands"):
            for ref in fact.get(key, []) if isinstance(fact.get(key, []), list) else []:
                if isinstance(ref, str):
                    counts["measure_refs"] += 1
                    counts["unresolved_measure_refs"] += int(ref not in measure_ids)
    return counts


def main():
    source = ROOT / "Data/validation.jsonl"
    raw_path = ROOT / "results/training/validation/checkpoint-430/raw-predictions.jsonl"
    eval_path = ROOT / "results/training/validation/checkpoint-430/strict-evaluation/evaluated-predictions.jsonl"
    out = ROOT / "results/audit"
    out.mkdir(parents=True, exist_ok=True)
    cases = {c["case_id"]: c for c in read_jsonl(source)}
    raw = {(r["case_id"], r["task"]): r for r in read_jsonl(raw_path)}
    evaluated = {(r["case_id"], r["task"]): r for r in read_jsonl(eval_path)}
    assert len(cases) == 317 and len(raw) == len(evaluated) == 634
    provenance = {"validation_sha256": sha256(source), "raw_predictions_sha256": sha256(raw_path),
                  "strict_evaluation_sha256": sha256(eval_path), "case_count": len(cases)}

    ec = Counter(); by_type = defaultdict(Counter); entity_cases = []
    rc = {g: {s: Counter() for s in ("group", "operation", "participants", "direction_operands", "attributes_values_units", "exact")} for g in GROUPS}
    relationship_cases = []; reference_totals = Counter(); disclosure_cases = []; dc = Counter(); gate_cases = []; gc = Counter(); oracle_cases = []; oc = Counter()
    for cid, case in cases.items():
        local = evaluated[(cid, "local_annotation")]
        try: diagnostic = json.loads(raw[(cid, "local_annotation")]["raw_output"])
        except (ValueError, TypeError): diagnostic = None
        gd = local_gold(case); gm = mentions(gd["documents"])
        pd = diagnostic.get("documents", []) if isinstance(diagnostic, dict) else []
        pm = mentions(pd) if isinstance(pd, list) else []
        pm = [m for m in pm if valid_span(m)]
        source_by_doc = {d["document_id"]: d["source_text"] for d in case["model_input"]["documents"]}
        exact = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] == b["entity_type"] and a["start"] == b["start"] and a["end"] == b["end"])
        overlap = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] == b["entity_type"] and a["start"] < b["end"] and b["start"] < a["end"])
        typ = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] == b["entity_type"])
        action = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] == b["entity_type"] and a["action"] == b["action"])
        wrong_type_overlap = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] != b["entity_type"] and a["start"] < b["end"] and b["start"] < a["end"])
        oob = sum(m["start"] < 0 or m["end"] > len(source_by_doc.get(m["document_id"], "")) for m in pm)
        byte_offset_candidates = matching(gm, pm, lambda a,b: a["document_id"] == b["document_id"] and a["entity_type"] == b["entity_type"] and
            b["start"] == len(source_by_doc.get(a["document_id"], "")[:a["start"]].encode("utf-8")) and
            b["end"] == len(source_by_doc.get(a["document_id"], "")[:a["end"]].encode("utf-8")) and
            (a["start"],a["end"]) != (b["start"],b["end"]))
        gold_pairs, pred_pairs = identity_pairs(gd["documents"]), identity_pairs(pd)
        pair_tp = len(gold_pairs & pred_pairs)
        ec.update(gold=len(gm), pred=len(pm), exact=exact, overlap=overlap, type_only=typ, type_action=action,
                  wrong_type_overlap=wrong_type_overlap, out_of_bounds=oob,
                  byte_offset_candidates=byte_offset_candidates, no_same_type_overlap_gold=len(gm)-overlap,
                  no_same_type_overlap_pred=len(pm)-overlap,
                  identity_pair_gold=len(gold_pairs), identity_pair_pred=len(pred_pairs), identity_pair_exact_tp=pair_tp,
                  invalid_json=int(diagnostic is None), schema_invalid=int(local["parsed_output"] is None))
        ambiguous = repeated = gold_bad = 0
        for m in gm:
            s = source_by_doc.get(m["document_id"], "")
            txt = s[m["start"]:m["end"]]
            if txt != next((x["text"] for d in case["private_ground_truth"]["documents"] if d["document_id"] == m["document_id"] for e in d["record"]["entities"] if e["entity_id"] == m["entity_id"] for x in e["mentions"] if x["start"] == m["start"] and x["end"] == m["end"]), txt): gold_bad += 1
            n = s.count(txt) if txt else 0
            repeated += n > 1; ambiguous += n != 1
        ec.update(repeated_gold_mentions=repeated, non_unique_gold_mentions=ambiguous, gold_text_offset_mismatches=gold_bad)
        for t in set(m["entity_type"] for m in gm+pm):
            a=[m for m in gm if m["entity_type"]==t]; b=[m for m in pm if m["entity_type"]==t]
            by_type[t].update(gold=len(a), pred=len(b), exact=matching(a,b,lambda x,y:x["document_id"]==y["document_id"] and x["start"]==y["start"] and x["end"]==y["end"]))
        entity_cases.append({"case_id":cid,"gold":len(gm),"pred":len(pm),"type_only_tp":typ,"overlap_tp":overlap,"exact_tp":exact,"wrong_type_overlap_pairs":wrong_type_overlap,"out_of_bounds":oob,"byte_offset_candidates":byte_offset_candidates,"identity_pair_gold":len(gold_pairs),"identity_pair_pred":len(pred_pairs),"identity_pair_exact_tp":pair_tp,"invalid_json":diagnostic is None,"schema_valid":local["parsed_output"] is not None})

        gf = gd["facts"]
        pf = diagnostic.get("facts", []) if isinstance(diagnostic,dict) and isinstance(diagnostic.get("facts"),list) else []
        refs = reference_errors(pf,pd,diagnostic.get("measures",[]) if isinstance(diagnostic,dict) and isinstance(diagnostic.get("measures"),list) else [])
        reference_totals.update(refs)
        row = {"case_id":cid,"gold_facts":len(gf),"pred_facts":len(pf),"schema_valid":local["parsed_output"] is not None,"groups":{}}
        row["reference_checks"] = dict(refs)
        for g in GROUPS:
            a=[f for f in gf if f.get("group")==g]; b=[f for f in pf if isinstance(f,dict) and f.get("group")==g]
            x={}
            for i,s in enumerate(("group","operation","participants","direction_operands","attributes_values_units","exact")):
                tp=multiset_tp([stages(f)[i] for f in a],[stages(f)[i] for f in b])
                rc[g][s].update(tp=tp,fp=len(b)-tp,fn=len(a)-tp)
                x[s]=tp
            row["groups"][g]={"gold":len(a),"pred":len(b),"matched":x}
        relationship_cases.append(row)

        gw = evaluated[(cid,"gateway_release")]; parsed=gw["parsed_output"]; gold=case["expected_model_output"]
        if parsed:
            nonexact={canonical_fact(f) for f in parsed["released_facts"]}-{canonical_fact(f) for f in gold["released_facts"]}
            if nonexact:
                facts=[f for f in parsed["released_facts"] if canonical_fact(f) in nonexact]
                gold_ops={(f["group"],f["operation"]) for f in gold["released_facts"]}
                all_private=defaultdict(list)
                for f in case["private_ground_truth"]["facts"]: all_private[(f["group"],f["operation"])].append(f["fact_id"])
                decisions={d["fact_id"]:d for d in case["private_ground_truth"].get("decisions",[])}
                tags=[]
                if any((f["group"],f["operation"]) in gold_ops for f in facts):tags.append("same_group_operation_as_public_gold")
                if any((f["group"],f["operation"]) not in gold_ops for f in facts):tags.append("operation_not_in_public_gold")
                if any((f["group"],f["operation"]) not in all_private for f in facts):tags.append("operation_not_in_private_facts")
                if any(any(decisions.get(fid,{}).get("effect")=="DENY" for fid in all_private.get((f["group"],f["operation"]),[])) for f in facts):tags.append("same_operation_as_private_denied_fact")
                if any(not f.get("document_ids") for f in facts):tags.append("empty_document_ids")
                dc.update(tags);dc["cases"]+=1;dc["nonexact_fact_count"]+=len(nonexact)
                disclosure_cases.append({"case_id":cid,"nonexact_fact_count":len(nonexact),"tags":tags,
                                         "raw_literal_leak":any(v in raw[(cid,"gateway_release")].get("raw_output","") for v in protected_literals(case))})
        if gold["decision"] != "DENY":
            causes=gate_causes(case,parsed)
            gc.update(causes);gc["releasable_cases"]+=1;gc["raw_model_deny"]+=int(parsed is not None and parsed["decision"]=="DENY")
            gc["post_gate_deny"]+=int(gw["released_output"]["decision"]=="DENY")
            gate_cases.append({"case_id":cid,"selected_gate_reason":gw["gate_reason"],"all_applicable_causes":causes,"raw_decision":parsed.get("decision") if parsed else None})
        candidate=gold
        released, reason=privacy_gate(case["model_input"],candidate,"gateway_release")
        releasable=gold["decision"]!="DENY"
        oc.update(cases=1,releasable=int(releasable),not_releasable=int(not releasable),
                  false_denial=int(releasable and released["decision"]=="DENY"),
                  false_allowance=int(not releasable and released["decision"]!="DENY"),
                  exact_release=int(released==gold),
                  literal_leak=int(any(v in json.dumps(released,ensure_ascii=False) for v in protected_literals(case))))
        oracle_cases.append({"case_id":cid,"gold_decision":gold["decision"],"gate_decision":released["decision"],"reason":reason})

    assert dc["cases"]==107 and gc["releasable_cases"]==131
    p=lambda count:prf(count,ec["pred"]-count,ec["gold"]-count)
    entity={"provenance":provenance,"definition":"One-to-one mention matching by document. Diagnostic parses raw JSON even when schema invalid; strict score remains separately reported. No-overlap counts are diagnostic proxies, not proved missing or hallucinated entities. Byte-offset candidates require exact UTF-8 byte coordinates; candidates do not prove model indexing convention.","totals":dict(ec),"metrics":{"type_only":p(ec["type_only"]),"type_action":p(ec["type_action"]),"same_type_overlap":p(ec["overlap"]),"exact_type_span":p(ec["exact"]),"exact_identity_pairs":prf(ec["identity_pair_exact_tp"],ec["identity_pair_pred"]-ec["identity_pair_exact_tp"],ec["identity_pair_gold"]-ec["identity_pair_exact_tp"])},"by_type":{k:dict(v) for k,v in by_type.items()},"cases":entity_cases}
    rel={"provenance":provenance,"definition":"Nested multiset upper bounds by fact fields; stage TP is not a chain of identical fact assignments. Schema-invalid JSON is diagnostic only. Reference checks resolve against prediction's own entity/measure tables, not gold.","reference_checks":dict(reference_totals),"by_group":{g:{s:dict(c) for s,c in stages_.items()} for g,stages_ in rc.items()},"cases":relationship_cases}
    disclosure={"provenance":provenance,"definition":"107 cases contain schema-valid public facts that differ from exact expected public facts. This is a nonexact-fact proxy, not proof of policy violation. Tags overlap; private facts used only for audit.","counts":dict(dc),"cases":disclosure_cases,"unmeasured":["semantic source presence","policy truth of each proposed fact","implicit or paraphrased relationship leakage"]}
    denial={"provenance":provenance,"counts":dict(gc),"cases":gate_cases,"note":"all_applicable_causes are overlapping checks; selected_gate_reason is first branch returned by current gate."}
    oracle={"provenance":provenance,"counts":dict(oc),"cases":oracle_cases,"method":"Candidate is expected_model_output; gate receives only model_input and candidate. Gold is never passed as runtime private_ground_truth. Literal-leak check is evaluator side.","limitation":"Zero literal leakage does not establish absence of semantic or compositional leakage."}
    for name,obj in (("entity-span-failure-analysis",entity),("relationship-failure-analysis",rel),("unauthorized-disclosure-analysis",disclosure),("false-denial-analysis",denial),("oracle-gate-test",oracle)):
        write_json(out/f"{name}.json",obj)
    print(json.dumps({"entity":entity["metrics"],"relationship":rel["by_group"],"disclosure":disclosure["counts"],"denial":denial["counts"],"oracle":oracle["counts"]},ensure_ascii=False))


if __name__=="__main__": main()
