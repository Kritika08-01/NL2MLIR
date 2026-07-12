import code
import subprocess
from unittest import result


from lark import Lark, Transformer

with open("grammar.lark") as f:
    grammar = f.read()

parser = Lark(grammar, parser="lalr")

class LLHDTransformer(Transformer):

    def __init__(self):
        self.outputs = {}
        self.temp_counter = 0
        self.label_counter = 0
        self.inputs = set()
        self.symbol_table = {}
        self.assigned_vars = set()
        self.types = {}
        self.registers = []
        self.assertions = []

    def new_temp(self):
        temp = f"%{self.temp_counter}"
        self.temp_counter += 1
        return temp
    
    def new_label(self):
        label = f"L{self.label_counter}"
        self.label_counter += 1
        return label

    def variable(self, items):
        name = str(items[0])
        self.inputs.add(name)
        typ = self.types.get(name, "i1")
        
        if name in self.symbol_table:
            return ( [], self.symbol_table[name], typ, name )
        return ([], f"%{name}", typ, name)

    def number(self, items):
        value = items[0]
        temp = self.new_temp()
        return (
             [f"{temp} = hw.constant {value} : i32"], temp, "i32"
        )
    
    def binary_op(self, items, op_name, typ):

        left_code, left_ref, _, left_expr = items[0]
        right_code, right_ref, _, right_expr = items[1]

        if left_ref.startswith("%") and not left_ref[1:].isdigit():
            self.types[left_ref[1:]] = typ

        if right_ref.startswith("%") and not right_ref[1:].isdigit():
            self.types[right_ref[1:]] = typ

        temp = self.new_temp()

        code = (
            left_code
            + right_code
            + [f"{temp} = {op_name} {left_ref}, {right_ref} : {typ}"]
        )

        expr_map = {
            "comb.and": "&",
            "comb.or": "|",
            "comb.add": "+",
            "comb.sub": "-",
            "comb.mul": "*",
            "comb.icmp eq": "==",
            "comb.icmp ne": "!="
        }

        expr = f"({left_expr} {expr_map[op_name]} {right_expr})"

        return (
            code,
            temp,
            typ,
            expr
        )
        
    def unary_op(self, items, op_name): 
        value_code, value_ref, value_type, expr = items[0] 
        temp = self.new_temp() 
        code = ( value_code 
                + [f"{temp} = {op_name} {value_ref} : i1"] ) 
        return (code, temp, value_type, expr)

    def and_op(self, items): 
        return self.binary_op(items, "comb.and", "i1") 
    def or_op(self, items): 
        return self.binary_op(items, "comb.or", "i1") 
    def equal_op(self, items): 
        return self.binary_op(items, "comb.icmp eq", "i1") 
    def not_equal_op(self, items): 
        return self.binary_op(items, "comb.icmp ne", "i1") 
    def not_op(self, items):
        value_code, value_ref, value_type, expr = items[0]

        one = self.new_temp()
        temp = self.new_temp()

        code = (
            value_code
            + [f"{one} = hw.constant 1 : i1"]
            + [f"{temp} = comb.xor {value_ref}, {one} : i1"]
        )

        return ( code, temp,value_type, f"(not {expr})")
    
    def condition(self, items): 
        return items[0]

    def stmt_list(self, items):
        code = []
        for stmt in items:
            if isinstance(stmt, tuple):
                code += stmt[0]
            else:
                code += stmt
        return code

    def block(self, items):
        return items[0]

    def function(self, items):
        return items[-1]

    def true_const(self, items): 
        temp = self.new_temp() 
        return (
            [f"{temp} = hw.constant 1 : i1"],
            temp,
            "i1", 
            "1"
        )
    
    def false_const(self, items): 
        temp = self.new_temp() 
        return (
                [f"{temp} = hw.constant 0 : i1"],
                temp,
                "i1",
                "0"
            )
    def lvalue(self, items):
        return str(items[0])

    def assign(self, items):

        name = items[0]
        value_code, value_ref, value_type, expr = items[1]
        self.types[name] = value_type
        self.assigned_vars.add(name)
        self.symbol_table[name] = value_ref
        self.outputs[name] = value_ref

        return (
            value_code,
            value_ref,
            name
        )

    def next_assign(self, items):
        target = str(items[0])
        value_code, value_ref, value_type, expr = items[1]
        self.assigned_vars.add(target)
        self.types[target] = value_type
        self.outputs[target] = f"%{target}"
        code = list(value_code)
        code.append(
            f"%{target} = seq.compreg {value_ref}, %clk : {value_type}"
        )
        return code
    
    def skip_stmt(self, items):
        return []
    
    def empty_stmt(self, items):
        return []
    
    def always_op(self, items):

        value_code, value_ref, value_type, expr = items[0]
        reg_name = f"always_{len(self.registers)}"
        self.registers.append(
            {
                "kind": "always",
                "name": reg_name,
                "signal": value_ref
            }
        )
        self.assertions.append({
            "kind": "always",
            "expr": expr
        })
        return (
            value_code,
            f"%{reg_name}",
            "i1",
            f"(always {expr})"
        )
        
    def if_stmt(self, items):

        cond_code, cond_ref, _ = items[0]

        then_code, then_ref, then_target = items[1]
        else_code, else_ref, else_target = items[2]

        mux_val = self.new_temp()

        code = []

        code += cond_code
        code += then_code
        code += else_code

        code.append(
            f"{mux_val} = comb.mux {cond_ref}, {then_ref}, {else_ref} : i1"
        )

        self.assigned_vars.add(then_target)
        self.outputs[then_target] = mux_val

        return code

    def implies(self, items):

        left_code, left_ref, _, left_expr = items[0]
        right_code, right_ref, _, right_expr = items[1]

        one = self.new_temp()
        temp_not = self.new_temp()
        temp_out = self.new_temp()

        code = (
            left_code
            + right_code
            + [ 
                f"{one} = hw.constant 1 : i1",
                f"{temp_not} = comb.xor {left_ref}, {one} : i1",
                f"{temp_out} = comb.or {temp_not}, {right_ref} : i1"
            ]
        )

        return ( code, temp_out, "i1", f"({left_expr} implies {right_expr})" )
    
    def eventually_op(self, items):
        value_code, value_ref, value_type, expr = items[0]
        monitor_name = f"eventually_{len(self.registers)}"
        self.registers.append(
            {
                "kind": "eventually",
                "name": monitor_name,
                "signal": value_ref
            }
        )
        self.assertions.append({
            "kind": "eventually",
            "expr": expr
        })

        return (
            value_code,
            f"%{monitor_name}",
            "i1", 
            expr
        )

    def while_stmt(self, items):
        cond_code, cond_ref, _ = items[0]
        body_code, body_ref, body_target = items[1]
        state = self.new_temp()
        next_state = self.new_temp()
        code = []
        code += cond_code
        code += body_code

        code.append(
            f"{state} = seq.compreg {body_ref}, %clk : i1"
        )
        code.append(
            f"{next_state} = comb.and {state}, {cond_ref} : i1"
        )
        
        self.assigned_vars.add(body_target)
        self.outputs[body_target] = next_state
        self.types[body_target] = "i1"

        return code   

    def add_op(self, items):
        return self.binary_op(items, "comb.add", "i32")

    def sub_op(self, items):
        return self.binary_op(items, "comb.sub", "i32")

    def mul_op(self, items):
        return self.binary_op(items, "comb.mul", "i32")

    def next_op(self, items):
        value_code, value_ref, value_type, expr = items[0]
        temp = self.new_temp()
        code = (
            value_code
            + [
                f"{temp} = seq.compreg {value_ref}, %clk : {value_type}"
            ]
        )
        return ( code, temp, value_type, f"(next {expr})")
    
    def start(self, items):

        body = items[0]
        for monitor in self.registers:
            reg = f"%{monitor['name']}"
            self.assigned_vars.add(monitor["name"])
            self.outputs[monitor["name"]] = reg
            self.types[monitor["name"]] = "i1"

        ports = [
            "    in %clk : !seq.clock",
            "    in %rst : i1"
        ]
        for var in sorted(self.inputs):
            if var not in self.assigned_vars:
                typ = self.types.get(var, "i1")
                ports.append(
                    f"    in %{var} : {typ}"
                )

        output_names = sorted(self.assigned_vars)
        for name in output_names:
            typ = self.types.get(name, "i1")
            ports.append(
                f"    out {name} : {typ}"
            )

        result = []
        result.append("hw.module @main(")
        result.append(",\n".join(ports))
        result.append(") {")

        for line in body:
            result.append(f"  {line}")

        for monitor in self.registers:
            if monitor["kind"] == "eventually":
                signal = monitor["signal"]
                reg = f"%{monitor['name']}"
                next_reg = self.new_temp()
                result.append(
                    f"  {next_reg} = comb.or {reg}, {signal} : i1"
                )
                c0 = self.new_temp()
                result.append(
                    f"  {c0} = hw.constant 0 : i1"
                )
                result.append(
                    f"  {reg} = seq.compreg {next_reg}, %clk reset %rst, {c0} : i1"
                )

            elif monitor["kind"] == "always":

                signal = monitor["signal"]
                reg = f"%{monitor['name']}"
                next_reg = self.new_temp()

                result.append(
                    f"  {next_reg} = comb.and {reg}, {signal} : i1"
                )
                c1 = self.new_temp()
                result.append(
                    f"  {c1} = hw.constant 1 : i1"
                )
                result.append(
                    f"  {reg} = seq.compreg {next_reg}, %clk reset %rst, {c1} : i1"
                )
                            
        if output_names:
            output_refs = [
                self.outputs[name]
                for name in output_names
            ]
            refs = ", ".join(output_refs)
            types = ", ".join(
                self.types[name]
                for name in output_names
            )
            result.append(
                f"  hw.output {refs} : {types}"
            )
        result.append("}")
        print("\nASSERTIONS:")
        for a in self.assertions:
            print(a)

        return "\n".join(result)

with open("example.tp") as f:
    code = f.read()

tree = parser.parse(code)
print("=== PARSE TREE ===")
print(tree.pretty())
transformer = LLHDTransformer()
mlir_code = transformer.transform(tree)
print("\n=== GENERATED MLIR ===\n")
print(mlir_code)
with open("output.mlir", "w") as f:
    f.write(mlir_code)

firtool = r"C:\firrtl-bin-windows-x64\firtool-1.149.0\bin\firtool.exe"
subprocess.run([
    firtool,
    "output.mlir"
])


