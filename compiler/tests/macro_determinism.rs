//! Macro output must be a function of the program text. This gate expands a
//! corpus of macros whose results depend on an iteration order, in several
//! separate processes, and requires byte-identical transcripts.
//!
//! Each child process gets its own hash seeds and address layout. The runs
//! also differ in macro engine, case order and the order the fixture
//! directory's files were created in.

use compiler::macro_system::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::process::Command;

const CHILD: &str = "RAYZOR_DETERMINISM_CHILD";
const FIXTURE: &str = "RAYZOR_DETERMINISM_FIXTURE";
const REVERSE: &str = "RAYZOR_DETERMINISM_REVERSE";
const BEGIN: &str = "<<<TRANSCRIPT";
const END: &str = "TRANSCRIPT>>>";

const CASES: &[(&str, &str)] = &[
    (
        "object-fields",
        r#"
class Builder { public static macro function make() {
    var o = {zeta: 1, alpha: 2, mid: 3, b: 4, a: 5};
    var built = {};
    for (name in ["q", "c", "m", "a"]) Reflect.setField(built, name, name.length);
    Reflect.deleteField(built, "c");
    Reflect.setField(built, "c", 9);
    var copy = Reflect.copy(o);
    return macro $v{[Reflect.fields(o).join(","), Reflect.fields(built).join(","),
        Reflect.fields(copy).join(","), Std.string(o), Std.string(built)].join("|")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "object-as-code",
        r#"
class Builder { public static macro function make() {
    var o = {zeta: 1, alpha: 2, mid: {y: 1, x: 2}};
    return macro $v{o};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "json",
        r#"
class Builder { public static macro function make() {
    var value = {zeta: 1, alpha: [1, 2], mid: {y: 1, x: 2}, b: null, a: "s"};
    return macro $v{haxe.Json.stringify(value) + haxe.Json.stringify(value, null, " ")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "string-map",
        r#"
class Builder { public static macro function make() {
    var m = new Map<String, Int>();
    for (k in ["zeta", "alpha", "mid", "b", "a", "k10", "k2", "k1", "extra1", "extra2"]) m.set(k, k.length);
    var out = [for (k in m.keys()) k].join(",") + "|" + [for (v in m) v].join(",") + "|";
    for (pair in m.keyValueIterator()) out += pair.key + "=" + pair.value + ",";
    m.remove("mid");
    m.set("mid", 0);
    m.set("alpha", 7);
    out += "|" + [for (k in m.keys()) k].join(",");
    return macro $v{out + "|" + m.toString()};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "int-map",
        r#"
class Builder { public static macro function make() {
    var m = new Map<Int, String>();
    for (k in [30, 5, 100, 2, 64, 7, -1, 1000]) m.set(k, "v" + k);
    var out = [for (k in m.keys()) k].join(",") + "|" + [for (v in m) v].join(",");
    m.remove(100);
    m.set(100, "again");
    return macro $v{out + "|" + [for (k in m.keys()) k].join(",")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "mixed-key-map",
        r#"
class Builder { public static macro function make() {
    var m = new Map<Dynamic, String>();
    m.set(1.5, "f");
    m.set(true, "b");
    m.set("s", "s");
    m.set(2, "i");
    m.set(0.5, "g");
    return macro $v{[for (k in m.keys()) Std.string(k)].join(",")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "class-fields",
        r#"
class Shape {
    public var zeta:Int; public var alpha:Int; var mid:Int;
    public static var Z:Int; public static var A:Int;
    public function new() { zeta = 1; alpha = 2; mid = 3; }
    public function zebra() {} public function ant() {}
    public static function sz() {} public static function sa() {}
}
enum Color { Red; Green; Rgb(r:Int); Blue; }
class Builder { public static macro function make() {
    var s = new Shape();
    return macro $v{[Type.getInstanceFields(Shape).join(","), Type.getClassFields(Shape).join(","),
        Type.getEnumConstructs(Color).join(","), Reflect.fields(s).join(",")].join("|")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "read-directory",
        r#"
class Builder { public static macro function make() {
    var dir = Sys.getEnv("RAYZOR_DETERMINISM_FIXTURE");
    return macro $v{sys.FileSystem.readDirectory(dir).join(",")};
} }
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "build-fields",
        r#"
import haxe.macro.Context;
import haxe.macro.Expr;
class Builder {
    macro public static function build():Array<Field> {
        var fields = Context.getBuildFields();
        var extra = ["zeta" => 1, "alpha" => 2, "mid" => 3];
        for (name in extra.keys()) {
            fields.push({name: name, access: [APublic, AStatic], kind: FVar(macro:Int, macro $v{extra[name]}), pos: Context.currentPos()});
        }
        return fields;
    }
}
@:build(Builder.build)
class Target {
    public var x:Int;
    public function new() {}
}
"#,
    ),
    (
        "call-order",
        r#"
class Builder {
    static var n = 0;
    public static macro function tick() { n++; return macro $v{n}; }
}
class Main { static function main() return [Builder.tick(), Builder.tick(), Builder.tick()]; }
"#,
    ),
    (
        "parallel-map",
        r#"
class Builder {
    static function describe(i:Int, base:Int):String {
        var m = new Map<String, Int>();
        for (k in ["zeta", "alpha", "mid", "b", "a"]) m.set(k + i, i * base);
        var o = {zeta: i, alpha: base, mid: 3};
        return [for (k in m.keys()) k].join("+") + "|" + [for (v in m) v].join("+") + "|"
            + Std.string(o) + "|" + Reflect.fields(o).join(",");
    }
    public static macro function make() {
        var base = 5;
        var rows = [for (i in 0...64) i].map(i -> describe(i, base));
        var kept = rows.filter(row -> row.length % 2 == 0);
        return macro $v{rows.join(";") + "~" + kept.length};
    }
}
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "parallel-effects",
        r#"
class Builder {
    static var seen = 0;
    public static macro function make() {
        var log = [];
        var rows = [for (i in 0...64) i].map(i -> {
            if (i % 10 == 9) log.push(i);
            if (i == 33) seen++;
            if (i % 16 == 15) trace("item " + i);
            return i * 2 + log.length;
        });
        return macro $v{rows.join(",") + "|" + log.join(",") + "|" + seen};
    }
}
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "parallel-fields",
        r#"
import haxe.macro.Context;
import haxe.macro.Expr;
class Builder {
    static function word(i:Int):String {
        var out = "";
        for (j in 0...(i % 5) + 2) out += String.fromCharCode(97 + (i * 7 + j * 3) % 26);
        return out;
    }
    macro public static function build():Array<Field> {
        var fields = Context.getBuildFields();
        var jobs = [for (i in 0...48) {name: "f" + i, text: word(i), at: Context.currentPos()}];
        var values = jobs.map(job -> job.text + ":" + job.name);
        for (i in 0...jobs.length) {
            fields.push({name: jobs[i].name, access: [APublic, AStatic], kind: FVar(macro:String, macro $v{values[i]}), pos: jobs[i].at});
        }
        return fields;
    }
}
@:build(Builder.build)
class Target {
    public function new() {}
}
"#,
    ),
    (
        "parallel-loop",
        r#"
class Builder {
    static function word(i:Int):String {
        var out = "";
        for (j in 0...(i % 5) + 2) out += String.fromCharCode(97 + (i * 7 + j * 3) % 26);
        return out;
    }
    public static macro function make() {
        var out = [];
        var seen = new Map<String, Int>();
        for (i in [for (k in 0...64) k]) {
            var key = word(i % 23);
            if (seen.exists(key)) {
                out.push("dup:" + key + ":" + seen.get(key));
            } else {
                seen.set(key, i);
                out.push(key);
            }
        }
        return macro $v{out.join(",") + "|" + [for (k in seen.keys()) k].join(",")};
    }
}
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "parallel-loop-effects",
        r#"
class Builder {
    static var seen = 0;
    public static macro function make() {
        var out = [];
        var total = 0;
        for (i in [for (k in 0...64) k]) {
            if (i % 9 == 8) total += i;
            if (i == 33) seen++;
            if (i == 50) continue;
            if (i == 61) break;
            out.push(i * 2 + total);
        }
        return macro $v{out.join(",") + "|" + total + "|" + seen};
    }
}
class Main { static function main() return Builder.make(); }
"#,
    ),
    (
        "parallel-loop-fields",
        r#"
import haxe.macro.Context;
import haxe.macro.Expr;
class Builder {
    static function word(i:Int):String {
        var out = "";
        for (j in 0...(i % 5) + 2) out += String.fromCharCode(97 + (i * 7 + j * 3) % 26);
        return out;
    }
    macro public static function build():Array<Field> {
        var fields = Context.getBuildFields();
        var names = new Map<String, Bool>();
        for (i in [for (k in 0...48) k]) {
            var name = "f" + (i % 40);
            if (names.exists(name)) continue;
            names.set(name, true);
            var at = Context.makePosition({file: "gen" + (i % 5) + ".txt", min: 0, max: 0});
            Context.registerModuleDependency("Target", "gen" + (i % 5) + ".txt");
            fields.push({name: name, access: [APublic, AStatic], kind: FVar(macro:String, macro $v{word(i)}), pos: at});
        }
        return fields;
    }
}
@:build(Builder.build)
class Target {
    public function new() {}
}
"#,
    ),
];

/// What expanding `source` produced: its diagnostics, each expansion's text and the whole tree.
fn expand(source: &str) -> String {
    let file = parser::parse_haxe_file("test.hx", source, false).expect("parse");
    let mut classes = class_registry::ClassRegistry::new();
    classes.register_file(&file);
    let result = MacroExpander::with_class_registry(classes).expand_file(file);
    let notes: Vec<_> = result
        .diagnostics
        .iter()
        .map(|diagnostic| format!("{:?}: {}", diagnostic.severity, diagnostic.message))
        .collect();
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.severity, MacroSeverity::Error)),
        "{notes:#?}"
    );
    let mut out = String::new();
    for note in &notes {
        writeln!(out, "diagnostic: {note}").unwrap();
    }
    writeln!(out, "expansions: {}", result.expansions_count).unwrap();
    for origin in &result.expansion_origins {
        writeln!(out, "origin: {:?}", origin.expanded_text).unwrap();
    }
    for (name, _) in &result.hooks {
        writeln!(out, "hook: {name}").unwrap();
    }
    writeln!(out, "{:#?}", result.file).unwrap();
    out
}

/// Every case's transcript, listed by case name whatever order they ran in.
fn transcript(reverse: bool) -> String {
    let mut cases: Vec<_> = CASES.iter().collect();
    if reverse {
        cases.reverse();
    }
    let done: BTreeMap<_, _> = cases
        .into_iter()
        .map(|(name, source)| (*name, expand(source)))
        .collect();
    done.iter()
        .map(|(name, text)| format!("== {name}\n{text}"))
        .collect()
}

struct Run<'a> {
    name: &'a str,
    vm: bool,
    /// Whether every map runs on four worker threads.
    threads: bool,
    reverse: bool,
    /// File names, in the order the fixture directory gets them.
    creation_order: &'a [&'a str],
}

const FILES: [&str; 6] = ["m", "b", "10", "a", "Z", "2"];

/// Runs `test` in a new process and returns what it printed between the markers.
fn child_output(test: &str, envs: &[(&str, &str)], removed: &[&str]) -> String {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", test, "--nocapture", "--test-threads=1"]);
    for name in removed {
        command.env_remove(name);
    }
    let output = command
        .env(CHILD, "1")
        .envs(envs.iter().copied())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "child failed:\n{text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let start = text.find(BEGIN).expect("child printed no transcript") + BEGIN.len();
    text[start..text.rfind(END).unwrap()].to_string()
}

fn first_difference(a: &str, b: &str) -> String {
    let mut case = "";
    for (number, (left, right)) in a.lines().zip(b.lines()).enumerate() {
        if let Some(name) = left.strip_prefix("== ") {
            case = name;
        }
        if left != right {
            return format!("case {case}, line {number}:\n  {left}\n  {right}");
        }
    }
    format!(
        "lengths differ: {} and {} lines",
        a.lines().count(),
        b.lines().count()
    )
}

#[test]
fn macro_output_is_the_same_in_every_process() {
    if std::env::var_os(CHILD).is_some() {
        print!(
            "{BEGIN}{}{END}",
            transcript(std::env::var_os(REVERSE).is_some())
        );
        return;
    }
    let base = std::env::temp_dir().join(format!("rayzor-determinism-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let reversed: Vec<&str> = FILES.iter().rev().copied().collect();
    let runs = [
        Run {
            name: "first",
            threads: false,
            vm: false,
            reverse: false,
            creation_order: &FILES,
        },
        Run {
            name: "again",
            threads: false,
            vm: false,
            reverse: false,
            creation_order: &FILES,
        },
        Run {
            name: "reversed cases",
            threads: false,
            vm: false,
            reverse: true,
            creation_order: &reversed,
        },
        Run {
            name: "vm",
            threads: false,
            vm: true,
            reverse: false,
            creation_order: &reversed,
        },
        Run {
            name: "vm, reversed cases",
            threads: false,
            vm: true,
            reverse: true,
            creation_order: &FILES,
        },
        Run {
            name: "threads",
            threads: true,
            vm: false,
            reverse: false,
            creation_order: &FILES,
        },
        Run {
            name: "vm, threads, reversed cases",
            threads: true,
            vm: true,
            reverse: true,
            creation_order: &reversed,
        },
    ];
    let mut results = Vec::new();
    for (index, run) in runs.iter().enumerate() {
        let fixture = base.join(index.to_string());
        std::fs::create_dir_all(fixture.join("sub")).unwrap();
        for name in run.creation_order {
            std::fs::write(fixture.join(name), "").unwrap();
        }
        let mut envs = vec![(FIXTURE, fixture.to_str().unwrap())];
        if run.reverse {
            envs.push((REVERSE, "1"));
        }
        if run.threads {
            envs.push(("RAYZOR_MACRO_THREADS", "4"));
            envs.push(("RAYZOR_MACRO_PARALLEL_MIN", "1"));
            envs.push(("RAYZOR_MACRO_PARALLEL_WORTH_US", "0"));
        }
        if run.vm {
            envs.push(("RAYZOR_MACRO_VM", "1"));
            envs.push(("RAYZOR_MACRO_VM_THRESHOLD", "0"));
        }
        let removed: &[&str] = if run.vm {
            &[]
        } else {
            envs.push(("RAYZOR_MACRO_VM", "0"));
            &["RAYZOR_MACRO_VM_THRESHOLD"]
        };
        let output = child_output("macro_output_is_the_same_in_every_process", &envs, removed);
        results.push((run.name, output));
    }
    let _ = std::fs::remove_dir_all(&base);
    let (first_name, first) = &results[0];
    for (name, output) in &results[1..] {
        assert!(
            output == first,
            "run '{name}' differs from run '{first_name}':\n{}",
            first_difference(first, output)
        );
    }
}

/// The runs above only mean something if a second process really reorders a
/// hash container; this checks that it does.
#[test]
fn separate_processes_order_a_std_hash_map_differently() {
    if std::env::var_os(CHILD).is_some() {
        let map: std::collections::HashMap<String, usize> = (0..24)
            .map(|number| (format!("key{number}"), number))
            .collect();
        let keys: Vec<_> = map.keys().cloned().collect();
        print!("{BEGIN}{}{END}", keys.join(","));
        return;
    }
    let test = "separate_processes_order_a_std_hash_map_differently";
    let first = child_output(test, &[], &[]);
    let second = child_output(test, &[], &[]);
    assert_ne!(
        first, second,
        "two processes iterated a std HashMap in the same order"
    );
}
