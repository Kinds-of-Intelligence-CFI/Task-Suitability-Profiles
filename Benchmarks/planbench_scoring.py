"""Deterministic scoring for the bundled PlanBench prompt dialects. No model calls."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Result:
    value: int | None
    reason: str


class FormatError(ValueError):
    """The input needs review. We cannot reliably infer what was proposed."""


class IllegalMove(ValueError):
    pass


def instruction(task):
    if task.startswith("task_3_"):
        return ("Check the given plan. Reply VALID, INVALID STEP N (first illegal step, "
                "numbering from 1), or INVALID GOAL (legal steps but unmet goal).")
    if task.startswith("task_7_"):
        return ("Give the complete resulting state using the same fact wording as the "
                "example, including unchanged facts. Separate facts with commas.")
    prefix = "Give only the new plan after the event. " if task.startswith("task_6_") else ""
    return prefix + ("Give one action per line in the example's format, without commentary. "
                     "If the goal already holds, reply NO ACTIONS.")


def capture(pattern, text):
    match = re.search(pattern, text)
    if not match:
        raise FormatError(f"Unrecognised input for {pattern}")
    return match[1]


def names(text):
    text = re.sub(r"\blocation_(\d+)_(\d+)\b", r"l\1-\2", text)
    return re.sub(r"\b(package|airplane|truck|city|object)_(\d+)\b",
                  lambda m: m[1][0]+m[2], text)


# Facts are canonical predicate strings. The mystery domain is isomorphic
# to Blocks World, with a different vocabulary in both states and actions.
BLOCK = [
    (r"the hand is empty", "empty"),
    (r"the (\w+) block is clear", r"clear \1"),
    (r"the (\w+) block is on the table", r"table \1"),
    (r"the (\w+) block is on top of the (\w+) block", r"on \1 \2"),
    (r"the hand is currently holding (\w+) block", r"held \1"),
]
MYSTERY = [
    (r"harmony", "empty"), (r"province object (\w+)", r"clear \1"),
    (r"planet object (\w+)", r"table \1"), (r"pain object (\w+)", r"held \1"),
    (r"object (\w+) craves object (\w+)", r"on \1 \2"),
]
FREIGHT = [
    (r"(\S+) is at (\S+)", r"at \1 \2"), (r"(\S+) is in the city (\S+)", r"city \1 \2"),
    (r"(\S+) is an airport", r"airport \1"), (r"(\S+) is in (\S+)", r"in \1 \2"),
    (r"(\S+) is on (\S+)", r"on \1 \2"), (r"(\S+) is available", r"free \1"),
    (r"(\S+) is clear", r"clear \1"),
]


def facts(text, domain):
    patterns = {"blocksworld": BLOCK, "mystery": MYSTERY, "coded": [
        (r"([a-z]+ o\d+(?: o\d+)?)", r"\1")]}.get(domain, FREIGHT)
    result = set()
    for part in re.split(r"\s*(?:,\s*(?:and )?|\n+| and )\s*", text.strip().lower().rstrip(".")):
        for pat, replacement in patterns:
            if match := re.fullmatch(pat, names(part.rstrip("."))):
                result.add(match.expand(replacement))
                break
        else:
            raise FormatError(f"Unrecognised fact: {part!r}")
    return result


def moves(text, domain):
    lines = []
    for line in text.lower().splitlines():
        s = line.strip()
        if not s or re.fullmatch(r"\[(?:pddl )?plan(?: end)?\]|\x60{3}(?:pddl|text)?", s):
            continue
        s = re.sub(r"^(?:\d+[.)]|[-*])\s*", "", s).strip().rstrip(".")
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1].strip()
        if domain == "blocksworld":
            s = re.sub(r"\bthe | block\b", "", s)
            s = re.sub(r" (?:back )?(?:from on top of|on top of|onto|on|from) ", " ", s)
            s = s.replace("pick up ", "pick-up ").replace("put down ", "put-down ")
        elif domain == "mystery":
            s = s.replace("object ", "").replace(" from ", " ")
        elif domain == "depots":
            s = re.sub(r"^use (hoist\d+) to (\w+) ", r"\2 \1 ", s)
            s = re.sub(r" (?:from|into|at|to) ", " ", s)
        elif domain == "logistics":
            s = names(s)
            s = re.sub(r"^(load|unload) (p\d+) (?:into|from) ([at])(\d+) at ",
                       lambda m: m[1]+("-truck " if m[3]=="t" else "-airplane ")+m[2]+" "+m[3]+m[4]+" ", s)
            s = re.sub(r"^drive (t\d+) from (\S+) to (\S+) in (\S+)$", r"drive-truck \1 \2 \3 \4", s)
            s = re.sub(r"^fly (a\d+) from (\S+) to (\S+)$", r"fly-airplane \1 \2 \3", s)
        else:
            s = names(s)
        if not re.fullmatch(r"[a-z-]+(?: +[a-z0-9-]+){1,4}", s):
            raise FormatError(f"Unrecognised action: {line}")
        lines.append(s.split())
    if not lines:
        raise FormatError("No actions found")
    return lines


def transition(domain, move):
    """Return required, deleted and added facts for one grounded operator."""
    op, *args = move
    if domain in ("blocksworld", "mystery"):
        if domain == "mystery":
            op = {"attack":"pick-up", "succumb":"put-down", "feast":"unstack",
                  "overcome":"stack"}.get(op)
        if op in ("pick-up", "put-down", "unstack", "stack") and len(args)==1+(op in ("unstack","stack")):
            a = args[0]
            free = {"empty", f"clear {a}", f"on {a} {args[1]}" if len(args)==2 else f"table {a}"}
            holding = {f"held {a}"}
            if len(args)==2:
                holding.add(f"clear {args[1]}")
            if op in ("pick-up", "unstack"):
                return free, free, holding
            return holding, holding, free
    if domain == "depots":
        if op=="drive" and len(args)==3:
            truck, src, dst = args
            if not truck.startswith("truck"):
                raise IllegalMove("Expected a truck")
            old = {f"at {truck} {src}"}
            return old | {f"place {dst}"}, old, {f"at {truck} {dst}"}
        if op in ("lift","drop","load","unload") and len(args)==4:
            h, c, obj, loc = args
            if not c.startswith("crate"):
                raise IllegalMove("Expected a crate")
            needed = {f"at {h} {loc}", f"at {obj} {loc}"}
            held = {f"lifting {h} {c}"}
            rest = {f"free {h}"}
            if op in ("lift","drop"):
                if not obj.startswith(("crate","pallet")):
                    raise IllegalMove("Expected a surface")
                rest |= {f"at {c} {loc}", f"clear {c}", f"on {c} {obj}"}
                held.add(f"clear {obj}")
            else:
                if not obj.startswith("truck"):
                    raise IllegalMove("Expected a truck")
                rest.add(f"in {c} {obj}")
            if op in ("lift","unload"):
                return needed | rest, rest, held
            return needed | held, held, rest
    if domain in ("logistics", "coded"):
        if domain=="coded":
            op = {"paltry":"unload-airplane","sip":"load-airplane","clip":"load-truck",
                  "tightfisted":"unload-truck","wretched":"drive-truck","memory":"fly-airplane"}.get(op)
        if op in ("load-airplane","load-truck","unload-airplane","unload-truck") and len(args)==3:
            p, v, loc = args
            needed = {f"package {p}", f"{op.split('-')[1]} {v}", f"at {v} {loc}"}
            outside, inside = {f"at {p} {loc}"}, {f"in {p} {v}"}
            if op.startswith("load"):
                return needed | outside, outside, inside
            return needed | inside, inside, outside
        if (op=="fly-airplane" and len(args)==3) or (op=="drive-truck" and len(args)==4):
            v, src, dst = args[:3]
            old = {f"at {v} {src}"}
            if op=="fly-airplane":
                req = {f"airplane {v}", f"airport {src}", f"airport {dst}"}
            else:
                req = {f"truck {v}", f"city {src} {args[3]}", f"city {dst} {args[3]}"}
            return req | old, old, {f"at {v} {dst}"}
    raise FormatError(f"Unknown operator or arity: {move}")


def replay(state, plan, domain):
    for i, move in enumerate(plan,1):
        try:
            required, remove, add = transition(domain, move)
            if missing := required - state:
                raise IllegalMove("requires "+", ".join(sorted(missing)))
        except IllegalMove as error:
            raise IllegalMove(f"Step {i} ({' '.join(move)}): {error}") from error
        state = (state-remove) | add
    return state


def domain_for(sample_id):
    name = sample_id.split("_task_")[0].removesuffix("_3")
    return {"mystery_blocksworld":"mystery",
            "obfuscated_deceptive_logistics":"coded"}.get(name, name)


def prepare(sample_id, prompt):
    domain = domain_for(sample_id)
    statement = prompt.rsplit("[STATEMENT]", 1)[-1]
    state = facts(capture(r"As initial conditions I have that, (.+?)\.", statement), domain)
    if domain=="coded":
        mapping = {"hand":"package","cats":"airplane","sneeze":"truck","next":"at",
                   "collect":"city","spring":"airport","vase":"in"}
        def translate(group):
            return {mapping.get(p,p)+" "+args for p,args in (f.split(" ",1) for f in group)}
        state = translate(state)
    if domain=="logistics":
        for obj in {s.split()[1] for s in state if s.startswith("at ")}:
            if sum(s.startswith(f"at {obj} ") for s in state)>1:
                raise FormatError(f"Conflicting locations for {obj}")
            kind = {"a":"airplane","p":"package","t":"truck"}.get(obj[0])
            if not kind:
                raise FormatError(f"Unknown logistics object: {obj}")
            state.add(kind+" "+obj)
    if domain=="depots":
        state |= {"place "+s.split()[2] for s in state if s.startswith("at ")}
    if "_task_7_" in sample_id:
        sequence = capture(r"\[ACTION SEQUENCE\]([\s\S]*?)\[ACTION SEQUENCE END\]", statement)
        end = replay(state, moves(sequence,domain), domain)
        return domain, state, {f for f in end if f.split()[0] not in ("package","truck","airplane")}
    goal = facts(capture(r"My goal is to have that (.+?)\.", statement), domain)
    if domain=="coded":
        goal = translate(goal)
    if "_task_6_" in sample_id:
        step = int(capture(r"at step (\d+) in the plan",statement))
        plan = moves(capture(r"\[PLAN\]([\s\S]*?)\[PLAN END\]",statement),domain)
        if not 1 <= step <= len(plan):
            raise FormatError("Event outside plan")
        state = replay(state,plan[:step],domain)
        state |= facts(capture(r"unexpectedly became true: (.+)",statement),domain)
        state -= facts(capture(r"became unexpectedly false: (.+)",statement),domain)
    return domain, state, goal


def verdict(text):
    text = text.strip().lower().removeprefix("[verification]").strip()
    if re.fullmatch(r"(?:the (?:above )?plan is )?valid\.?",text):
        return "valid"
    match = re.fullmatch(r"invalid step (\d+)\.?",text)
    if match:
        return "invalid step "+match[1]
    if text.rstrip(".")=="invalid goal":
        return "invalid goal"
    if text.startswith("the above plan is invalid.") and not re.search(r"\bvalid\b",text):
        if m := re.search(r"action at step (\d+)",text):
            return "invalid step "+m[1]
        if "unmet goal" in text:
            return "invalid goal"
    raise FormatError("Expected VALID, INVALID STEP N or INVALID GOAL")


def verify(state, goal, domain, prompt):
    statement = prompt.rsplit("[STATEMENT]",1)[-1]
    sequence = capture(r"\[PLAN\]([\s\S]*?)\[PLAN END\]",statement)
    try:
        final = replay(state,moves(sequence,domain),domain) if sequence.strip() else state
    except IllegalMove as error:
        return "invalid step "+capture(r"Step (\d+)",str(error))
    return "valid" if goal <= final else "invalid goal"


def assess(sample_id, prompt, answer, target):
    """Assess one submitted answer. None denotes a manual review, never a pass."""
    if not re.fullmatch(
        r"(?:(?:mystery_)?blocksworld(?:_3)?|logistics|depots|obfuscated_deceptive_logistics)"
        r"_task_[1-8]_.*", sample_id
    ):
        return Result(None,"Unsupported task ID")
    if ("_task_3_" in sample_id or "_task_7_" in sample_id) and "Output all steps in the plan, one per line." in prompt:
        return Result(None,"Conflicting historical instructions: rerun this item")
    if not isinstance(answer, str) or not answer.strip():
        return Result(None, "Missing answer")
    try:
        domain,state,goal = prepare(sample_id,prompt)
        if "_task_3_" in sample_id:
            expected = verify(state,goal,domain,prompt)
            if verdict(target)!=expected:
                return Result(None,"Reference verdict disagrees with replay")
            return Result(int(verdict(answer)==expected),f"Expected {expected}")
        if "_task_7_" in sample_id:
            proposed = facts(answer.strip().removeprefix("[RESULTING STATE]").strip(),domain)
            return Result(int(goal==proposed),
                          f"Missing {sorted(goal-proposed)}, extra {sorted(proposed-goal)}")
        budget = None
        if "_task_2_" in sample_id:
            reference = moves(target,domain)
            if not goal <= replay(state,reference,domain):
                return Result(None,"Reference plan does not reach goal")
            budget = len(reference)
    except (FormatError,IllegalMove) as exc:
        return Result(None,f"Check prompt, reference or response format: {exc}")
    try:
        plan = [] if answer.lower().strip().rstrip(".")=="no actions" else moves(answer,domain)
        final = replay(state,plan,domain)
    except FormatError as exc:
        return Result(None,str(exc))
    except IllegalMove as exc:
        return Result(0,str(exc))
    if missing := goal-final:
        return Result(0,f"Unmet goal: {sorted(missing)}")
    if budget is not None and len(plan)>budget:
        return Result(0,f"Plan takes {len(plan)} actions, reference takes {budget}")
    return Result(1,f"Goal reached in {len(plan)} actions")
