fn disasm(src: &str) -> String {
    tern::disasm_source(src).expect("disasm")
}

#[test]
fn straight_line_code() {
    let src = "let x = 1 + 2;\nprint(x * 2.0 == 1.0);";
    // (type error) -> make sure disasm requires a well-typed program
    assert_eq!(
        tern::disasm_source(src).unwrap_err(),
        "type error at 2:7: operator * not supported for int and float"
    );
    let src = "let x = 1 + 2;\nvar s = \"n=\" + str(x);\nprint([s]);";
    let expected = "\
== main (slots: 2) ==
0000  PUSH_INT 1
0001  PUSH_INT 2
0002  ADD
0003  STORE 0 ; x
0004  PUSH_STR \"n=\"
0005  LOAD 0 ; x
0006  CALL_BUILTIN str 1
0007  ADD
0008  STORE 1 ; s
0009  LOAD 1 ; s
0010  ARRAY 1
0011  CALL_BUILTIN print 1
0012  POP
0013  PUSH_UNIT
0014  RET
";
    assert_eq!(disasm(src), expected);
}

#[test]
fn control_flow_and_functions() {
    let src = "\
fn countdown(n: int) -> int {
    var i = n;
    while i > 0 {
        if i == 3 {
            break;
        }
        i = i - 1;
    }
    return i;
}
print(countdown(5) != 0 && true);
";
    let expected = "\
== main (slots: 0) ==
0000  PUSH_INT 5
0001  CALL countdown 1
0002  PUSH_INT 0
0003  NE
0004  DUP
0005  JUMP_IF_FALSE 0008
0006  POP
0007  PUSH_BOOL true
0008  CALL_BUILTIN print 1
0009  POP
0010  PUSH_UNIT
0011  RET

== fn countdown/1 (slots: 2) ==
0000  LOAD 0 ; n
0001  STORE 1 ; i
0002  LOAD 1 ; i
0003  PUSH_INT 0
0004  GT
0005  JUMP_IF_FALSE 0016
0006  LOAD 1 ; i
0007  PUSH_INT 3
0008  EQ
0009  JUMP_IF_FALSE 0011
0010  JUMP 0016
0011  LOAD 1 ; i
0012  PUSH_INT 1
0013  SUB
0014  STORE 1 ; i
0015  JUMP 0002
0016  LOAD 1 ; i
0017  RET
0018  PUSH_UNIT
0019  RET
";
    assert_eq!(disasm(src), expected);
}

#[test]
fn shadowing_allocates_new_slots_and_else_branches() {
    let src =
        "let a = 1;\n{ let a = a; print(a); }\nif a < 2 { print(-a); } else { print(!false); }";
    let expected = "\
== main (slots: 2) ==
0000  PUSH_INT 1
0001  STORE 0 ; a
0002  LOAD 0 ; a
0003  STORE 1 ; a
0004  LOAD 1 ; a
0005  CALL_BUILTIN print 1
0006  POP
0007  LOAD 0 ; a
0008  PUSH_INT 2
0009  LT
0010  JUMP_IF_FALSE 0016
0011  LOAD 0 ; a
0012  NEG
0013  CALL_BUILTIN print 1
0014  POP
0015  JUMP 0020
0016  PUSH_BOOL false
0017  NOT
0018  CALL_BUILTIN print 1
0019  POP
0020  PUSH_UNIT
0021  RET
";
    assert_eq!(disasm(src), expected);
}
