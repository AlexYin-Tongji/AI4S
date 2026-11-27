"""Standalone interpreter and replay entry point for the numerical Python subset.

Model source is parsed as data. Module imports are resolved in the supplied source
dictionary or a fixed mathematical function table. No model code is passed to Python exec.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import random
import re
import statistics
import sys
from pathlib import Path


MAX_ITEMS = 8192
MATH = {n: getattr(math, n) for n in (
    "sin", "cos", "tan", "exp", "expm1", "sqrt", "log", "log1p", "log10", "tanh",
    "floor", "ceil", "fabs", "hypot", "isfinite", "erf", "atan2", "pi", "e", "tau",
)}
BINARY = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
          ast.Div:operator.truediv, ast.FloorDiv:operator.floordiv, ast.Mod:operator.mod, ast.Pow:operator.pow}
COMPARE = {ast.Eq:operator.eq, ast.NotEq:operator.ne, ast.Lt:operator.lt, ast.LtE:operator.le,
           ast.Gt:operator.gt, ast.GtE:operator.ge}
ALLOWED = (
    ast.Module, ast.Import, ast.ImportFrom, ast.alias, ast.FunctionDef, ast.arguments, ast.arg,
    ast.Assign, ast.AugAssign, ast.Return, ast.Expr, ast.For, ast.If, ast.While, ast.Pass,
    ast.Break, ast.Continue, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.ListComp, ast.comprehension, ast.IfExp, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Call, ast.Attribute, ast.And, ast.Or, ast.USub, ast.UAdd, ast.Not,
    *BINARY.keys(), *COMPARE.keys(),
)


def safe_module_name(name):
    return (bool(re.fullmatch("[a-z][a-z0-9_]{0,39}", name))
            and name not in sys.stdlib_module_names and name not in {"replay", "con", "nul", "aux", "prn"}
            and not re.fullmatch(r"(com|lpt)[1-9]", name))


def numeric(value):
    if type(value) not in (float, int, bool) or abs(value) > 1e100 or not math.isfinite(value):
        raise ValueError("Expected a finite bounded number.")
    return value


def safe_container_item(value, depth=0):
    """Allow finite scalars or bounded 1D/2D numeric lists (e.g., payoff matrices, Q-tables)."""
    if type(value) in (float, int, bool):
        return numeric(value)
    if type(value) is list and depth < 1 and len(value) <= MAX_ITEMS:
        return [numeric(x) for x in value]
    raise ValueError("Only finite numbers or bounded 1D/2D numeric lists are supported.")


def integer(value):
    if type(value) is not int:
        raise ValueError("Expected an integer index or range bound.")
    return value


class _Return(Exception):
    pass


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class Program:
    def __init__(self, files):
        if not (isinstance(files, dict) and 1 <= len(files) <= 8 and "experiment.py" in files):
            raise ValueError("Supply experiment.py and at most seven helper files.")
        self.functions = {}
        self.imports = {}
        self.constants = {}
        for filename, source in files.items():
            module = filename.removesuffix(".py")
            if filename != module + ".py" or not safe_module_name(module):
                raise ValueError("Use plain, non-reserved Python module filenames.")
            if not isinstance(source, str) or len(source) > 16000:
                raise ValueError(f"{filename}: source exceeds 16000 characters.")
            try:
                tree = ast.parse(source, filename)
            except (SyntaxError, RecursionError) as exc:
                raise ValueError(f"{filename}: {exc}") from exc
            nodes = list(ast.walk(tree))
            if len(nodes) > 2200:
                raise ValueError(f"{filename}: too many instructions.")
            for node in nodes:
                if not isinstance(node, ALLOWED):
                    raise ValueError(f"{filename}:{getattr(node,'lineno',1)}: unsupported {type(node).__name__}.")
                if isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
                    raise ValueError(f"{filename}:{node.lineno}: private identifiers are unavailable.")
                if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                    raise ValueError(f"{filename}:{node.lineno}: private attributes are unavailable.")
            imports = self.imports[module] = {}
            for item in tree.body:
                if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                    continue
                if isinstance(item, (ast.Import, ast.ImportFrom)):
                    if isinstance(item, ast.ImportFrom) and (item.level or not item.module):
                        raise ValueError(f"{filename}:{item.lineno}: only explicit module names are supported.")
                    for alias in item.names:
                        name = alias.asname or alias.name
                        target = alias.name if isinstance(item, ast.Import) else item.module
                        member = None if isinstance(item, ast.Import) else alias.name
                        if target not in ("math", "random") and target + ".py" not in files:
                            raise ValueError(f"{filename}:{item.lineno}: module {target} is unavailable.")
                        if member and member.startswith("_") or name in imports:
                            raise ValueError(f"{filename}:{item.lineno}: invalid import binding.")
                        imports[name] = (target, member)
                elif (isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name)
                      and item.targets[0].id.isupper() and isinstance(item.value, ast.Constant)):
                    self.constants[module,item.targets[0].id] = numeric(item.value.value)
                elif isinstance(item, ast.FunctionDef):
                    args = item.args
                    if (item.name.startswith("_") or (module, item.name) in self.functions or
                        item.decorator_list or item.returns or args.vararg or args.kwarg or args.kwonlyargs or
                        args.posonlyargs or args.defaults or len(args.args)>16 or
                        any(a.annotation or a.arg.startswith("_") for a in args.args)):
                        raise ValueError(f"{filename}:{item.lineno}: use a simple positional function signature.")
                    self.functions[module, item.name] = item
                else:
                    raise ValueError(f"{filename}:{item.lineno}: put calculations inside functions.")
        entry = self.functions.get(("experiment", "run"))
        mech_entry = self.functions.get(("experiment", "run_mechanism"))
        if entry is not None:
            if [a.arg for a in entry.args.args] != ["parameters", "data", "seed"]:
                raise ValueError("experiment.py must define run(parameters, data, seed).")
        elif mech_entry is not None:
            if [a.arg for a in mech_entry.args.args] != ["mechanism_id", "parameters", "data", "seed"]:
                raise ValueError("experiment.py must define run_mechanism(mechanism_id, parameters, data, seed).")
        else:
            raise ValueError("experiment.py must define run(parameters, data, seed) or run_mechanism(mechanism_id, parameters, data, seed).")

    def run(self, parameters, data, seed):
        self.remaining = 450000
        self.depth = 0
        return numeric(self.call_user("experiment", "run", [dict(parameters), {k:tuple(v) for k,v in data.items()}, seed]))

    def run_mechanism(self, mechanism_id, parameters, data, seed):
        self.remaining = 450000
        self.depth = 0
        if ("experiment", "run_mechanism") in self.functions:
            return numeric(self.call_user("experiment", "run_mechanism", [
                str(mechanism_id), dict(parameters), {k: tuple(v) for k, v in data.items()}, seed,
            ]))
        params = dict(parameters)
        params["mechanism_id"] = str(mechanism_id)
        return numeric(self.call_user("experiment", "run", [params, {k: tuple(v) for k, v in data.items()}, seed]))

    def tick(self, count=1):
        self.remaining -= count
        if self.remaining < 0:
            raise ValueError("Numerical work budget exhausted for this replicate.")

    def call_user(self, module, name, args):
        fn = self.functions.get((module,name))
        if not fn or len(args) != len(fn.args.args) or self.depth >= 24:
            raise ValueError(f"Unknown function, signature mismatch or call depth limit: {module}.{name}.")
        self.depth += 1
        env = {a.arg:x for a,x in zip(fn.args.args,args)}
        try:
            self.block(module,fn.body,env)
        except _Return as ret:
            return ret.args[0]
        finally:
            self.depth -= 1
        raise ValueError(f"{module}.{name} did not return a value.")

    def block(self, module, statements, env):
        for stmt in statements:
            self.tick()
            try:
                self.statement(module, stmt, env)
            except (ValueError, ArithmeticError, IndexError, KeyError, TypeError) as ex:
                message = str(ex)
                if message.startswith("At "):
                    raise
                raise ValueError(f"At {module}.py:{stmt.lineno}: {message}") from ex

    def assign(self, target, value, module, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if type(value) not in (tuple, list) or len(value) != len(target.elts):
                raise ValueError("Tuple unpacking requires an equal-length sequence.")
            for name, part in zip(target.elts, value):
                self.assign(name,part,module,env)
        elif isinstance(target,ast.Subscript):
            lst = self.expr(target.value,module,env)
            if type(lst) is list:
                lst[integer(self.expr(target.slice,module,env))] = safe_container_item(value)
            elif type(lst) is dict:
                key = self.expr(target.slice, module, env)
                if type(key) is not str or len(key) > 64 or len(lst) >= 64:
                    raise ValueError("Local dict keys must be short strings with at most 64 entries.")
                lst[key] = safe_container_item(value)
            else:
                raise ValueError("Only a local numeric list or dict can be modified.")
        else:
            raise ValueError("Expected a local name or a local list element.")

    def statement(self, module, s, env):
        ev = lambda n: self.expr(n,module,env)
        if isinstance(s,ast.Assign):
            value = ev(s.value)
            for t in s.targets:
                self.assign(t,value,module,env)
        elif isinstance(s,ast.AugAssign):
            self.assign(s.target,self.binary(s.op,ev(s.target),ev(s.value)),module,env)
        elif isinstance(s,ast.Return):
            raise _Return(ev(s.value))
        elif isinstance(s,ast.If):
            self.block(module,s.body if ev(s.test) else s.orelse,env)
        elif isinstance(s,(ast.For,ast.While)):
            if s.orelse:
                raise ValueError("Loop else blocks are unsupported.")
            seq = ev(s.iter) if isinstance(s,ast.For) else None
            if isinstance(s,ast.For) and (type(seq) not in (list,tuple,range) or len(seq)>MAX_ITEMS):
                raise ValueError("For loops require a bounded sequence.")
            it = iter(seq) if seq is not None else None
            while True:
                self.tick()
                if it is not None:
                    try:
                        value = next(it)
                    except StopIteration:
                        break
                    self.assign(s.target,value,module,env)
                elif not ev(s.test):
                    break
                try:
                    self.block(module,s.body,env)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(s,ast.Expr):
            ev(s.value)
        elif isinstance(s,ast.Break):
            raise _Break()
        elif isinstance(s,ast.Continue):
            raise _Continue()
        elif not isinstance(s,ast.Pass):
            raise ValueError("Unsupported statement in function.")

    def binary(self, op, left, right):
        if isinstance(op,ast.Mult) and type(left) is list and type(right) is int:
            if right<0 or len(left)*right>MAX_ITEMS:
                raise ValueError("List allocation exceeds the size limit.")
            self.tick(len(left)*right)
            return left*right
        a, b = numeric(left), numeric(right)
        if isinstance(op,ast.Pow) and abs(b)>16:
            raise ValueError("Exponent outside the bounded numerical range.")
        return numeric(BINARY[type(op)](a,b))

    def expr(self,n,module,env):
        self.tick()
        ev = lambda item:self.expr(item,module,env)
        if isinstance(n,ast.Constant):
            if type(n.value) is str and len(n.value)<=512:
                return n.value
            return numeric(n.value)
        if isinstance(n,ast.Name):
            if n.id in env:
                return env[n.id]
            if (module,n.id) in self.constants:
                return self.constants[module,n.id]
            imported = self.imports[module].get(n.id)
            if imported in self.constants:
                return self.constants[imported]
            if self.imports[module].get(n.id) in (("math","pi"),("math","e"),("math","tau")):
                return MATH[self.imports[module][n.id][1]]
            raise ValueError(f"Unknown variable {n.id}.")
        if isinstance(n,(ast.List,ast.Tuple)):
            if len(n.elts) > MAX_ITEMS:
                raise ValueError("List allocation exceeds the size limit.")
            return [safe_container_item(ev(x)) for x in n.elts]
        if isinstance(n, ast.Dict):
            if len(n.keys) > 64:
                raise ValueError("Dict allocation exceeds 64 keys.")
            out_dict = {}
            for k_node, v_node in zip(n.keys, n.values):
                if k_node is None:
                    raise ValueError("Dict unpacking is unsupported.")
                k_val = ev(k_node)
                if type(k_val) is not str or len(k_val) > 64:
                    raise ValueError("Dict keys must be short strings.")
                out_dict[k_val] = safe_container_item(ev(v_node))
            return out_dict
        if isinstance(n, ast.ListComp):
            if len(n.generators) != 1 or n.generators[0].is_async:
                raise ValueError("Use one bounded iteration per list comprehension.")
            comp = n.generators[0]
            seq = ev(comp.iter)
            if type(seq) not in (range,tuple,list) or len(seq)>MAX_ITEMS:
                raise ValueError("List comprehension requires a bounded sequence.")
            inner = dict(env)
            out = []
            for item in seq:
                self.tick()
                self.assign(comp.target,item,module,inner)
                if all(self.expr(test,module,inner) for test in comp.ifs):
                    out.append(safe_container_item(self.expr(n.elt,module,inner)))
            return out
        if isinstance(n,ast.Subscript):
            value = ev(n.value)
            if isinstance(n.slice, ast.Slice):
                if type(value) not in (list, tuple):
                    raise ValueError("Slicing requires a list or tuple.")
                lo = integer(ev(n.slice.lower)) if n.slice.lower is not None else None
                hi = integer(ev(n.slice.upper)) if n.slice.upper is not None else None
                st = integer(ev(n.slice.step)) if n.slice.step is not None else None
                return value[slice(lo, hi, st)]
            key = ev(n.slice)
            if type(value) is dict and type(key) is str:
                return value[key]
            if type(value) in (list,tuple,range):
                return value[integer(key)]
            raise ValueError("Invalid input or list subscript.")
        if isinstance(n,ast.BinOp):
            return self.binary(n.op,ev(n.left),ev(n.right))
        if isinstance(n,ast.UnaryOp):
            v=ev(n.operand)
            return not v if isinstance(n.op,ast.Not) else (-numeric(v) if isinstance(n.op,ast.USub) else numeric(v))
        if isinstance(n,ast.BoolOp):
            for x in n.values:
                v=ev(x)
                if (isinstance(n.op,ast.And) and not v) or (isinstance(n.op,ast.Or) and v):
                    return v
            return v
        if isinstance(n,ast.IfExp):
            return ev(n.body if ev(n.test) else n.orelse)
        if isinstance(n,ast.Compare):
            left = ev(n.left)
            for op,x in zip(n.ops,n.comparators):
                right = ev(x)
                if type(left) is str and type(right) is str and isinstance(op, (ast.Eq, ast.NotEq)):
                    if not COMPARE[type(op)](left, right):
                        return False
                else:
                    if not COMPARE[type(op)](numeric(left), numeric(right)):
                        return False
                left=right
            return True
        if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name):
            if self.imports[module].get(n.value.id)==("math",None) and n.attr in ("pi","e","tau"):
                return MATH[n.attr]
            target, member = self.imports[module].get(n.value.id, (None,None))
            if not member and (target,n.attr) in self.constants:
                return self.constants[target,n.attr]
        if isinstance(n,ast.Call):
            return self.call(n, module, env)
        raise ValueError("Unsupported numerical expression.")

    def call(self,n,module,env):
        ev = lambda x:self.expr(x,module,env)
        args=[ev(x) for x in n.args]
        if n.keywords:
            raise ValueError("Use positional arguments.")
        f=n.func
        if isinstance(f,ast.Name):
            name=f.id
            if name in self.imports[module]:
                source, member=self.imports[module][name]
            elif (module,name) in self.functions:
                return self.call_user(module,name,args)
            else:
                return self.builtin(name,args)
        elif isinstance(f,ast.Attribute) and isinstance(f.value,ast.Name):
            obj=env.get(f.value.id)
            if type(obj) is list and f.attr=="append" and len(args)==1 and len(obj)<MAX_ITEMS:
                obj.append(safe_container_item(args[0]))
                return 0
            if type(obj) is dict and f.attr == "get" and 1 <= len(args) <= 2 and type(args[0]) is str:
                return obj.get(args[0], args[1] if len(args) == 2 else 0.0)
            if type(obj) is random.Random and f.attr in ("random","uniform","gauss","randint"):
                return numeric(getattr(obj,f.attr)(*(numeric(x) for x in args)))
            source,binding=self.imports[module].get(f.value.id,(None,None))
            if binding or source is None:
                raise ValueError("Only local helper modules and documented numeric methods are callable.")
            member=f.attr
        else:
            raise ValueError("Invalid function target.")
        if source=="math" and member in MATH and callable(MATH[member]):
            return numeric(MATH[member](*(numeric(x) for x in args)))
        if source=="random" and member=="Random" and len(args)==1:
            return random.Random(integer(args[0]))
        return self.call_user(source,member,args)

    def builtin(self,name,args):
        if name in ("zip", "enumerate") and 1 <= len(args) <= (1 if name=="enumerate" else 8):
            if not all(type(s) in (list, tuple, range) and len(s)<=MAX_ITEMS for s in args):
                raise ValueError("Expected bounded numeric sequences.")
            self.tick(min(map(len,args))*len(args))
            return list((enumerate if name == "enumerate" else zip)(*args))
        if name=="range" and 1<=len(args)<=3:
            r=range(*(integer(x) for x in args))
            if len(r)>MAX_ITEMS:
                raise ValueError("Range exceeds iteration limit.")
            return r
        if name=="len" and len(args)==1 and type(args[0]) in (list,tuple,range,dict):
            return len(args[0])
        if name in ("sum","max","min"):
            seq=args[0] if len(args)==1 and type(args[0]) in (list,tuple,range) else args
            self.tick(len(seq))
            return numeric({"sum":sum,"max":max,"min":min}[name](numeric(x) for x in seq))
        if name in ("int","abs","float","round"):
            return numeric({"int":int,"abs":abs,"float":float,"round":round}[name](*(numeric(x) for x in args)))
        raise ValueError(f"Builtin {name} is unavailable.")


def main():
    folder=Path(__file__).resolve().parent
    inputs=json.loads((folder/"inputs.json").read_text("utf-8"))
    files={name:(folder/name).read_text("utf-8") for name in inputs["source_files"]
           if name.endswith(".py") and safe_module_name(name[:-3])}
    interpreter=Program(files)
    mechanism_ids=inputs.get("mechanism_ids") or []
    output=[]
    mechanism_measurements={}
    if mechanism_ids and inputs.get("scoring_mode") == "mechanism_ablation":
        for hid in mechanism_ids:
            hid_rows=[]
            for condition in inputs["conditions"]:
                reps=[{"seed":seed,"value":interpreter.run_mechanism(hid,condition["parameters"],inputs["data_series"],seed)}
                      for seed in inputs["seeds"]]
                vals=[r["value"] for r in reps]
                hid_rows.append({"condition":condition["name"],"parameters":condition["parameters"],
                                 "mean":statistics.mean(vals),"sd":statistics.stdev(vals) if len(vals)>1 else 0.0,
                                 "replicates":reps})
            base=next(r for r in hid_rows if r["condition"]==inputs["baseline_condition"])
            for row in hid_rows:
                row["delta_from_baseline"]=row["mean"]-base["mean"]
            mechanism_measurements[hid]=hid_rows
        output=mechanism_measurements[mechanism_ids[0]]
    else:
        for condition in inputs["conditions"]:
            reps=[{"seed":seed,"value":interpreter.run(condition["parameters"],inputs["data_series"],seed)}
                  for seed in inputs["seeds"]]
            vals=[r["value"] for r in reps]
            output.append({"condition":condition["name"],"parameters":condition["parameters"],
                           "mean":statistics.mean(vals),"sd":statistics.stdev(vals) if len(vals)>1 else 0.0,
                           "replicates":reps})
        base=next(r for r in output if r["condition"]==inputs["baseline_condition"])
        for row in output:
            row["delta_from_baseline"]=row["mean"]-base["mean"]
    payload={"metric":inputs["metric_name"],"units":inputs["metric_units"],"measurements":output}
    if mechanism_measurements:
        payload["mechanism_measurements"]=mechanism_measurements
    (folder/"results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),
                                       encoding="utf-8")


if __name__=="__main__":
    main()
