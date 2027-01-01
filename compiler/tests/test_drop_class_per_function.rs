use compiler::ir::{IrFunction, IrFunctionId, IrInstruction};
use compiler::pipeline::{HaxeCompilationPipeline, PipelineConfig};

const SOURCE: &str = r#"
@:derive(Drop) @:move
class Token {
    public var raw:Int;
    public function new(id:Int) raw = id;
    public function drop():Void {
        Sys.println("drop " + raw);
    }
}

class Holder {
    public var token:Null<Token>;
    public function new() {}
}

class Main {
    static function local() {
        var t = new Token(1);
        Sys.println(t.raw);
    }

    static function holder() {
        var h = new Holder();
        Sys.println(h.token == null);
    }

    static function main() {
        local();
        holder();
    }
}
"#;

fn drop_calls(source: &str, function: &str) -> usize {
    // Unoptimized, so that inlining leaves the calls where lowering put them.
    let config = PipelineConfig {
        enable_mir_optimization: false,
        ..PipelineConfig::default()
    };
    let mut pipeline = HaxeCompilationPipeline::with_config(config);
    let result = pipeline.compile_file("Main.hx", source);
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let functions: Vec<&IrFunction> = result
        .mir_modules
        .iter()
        .flat_map(|m| m.functions.values())
        .collect();
    let drop_ids: Vec<IrFunctionId> = functions
        .iter()
        .filter(|f| f.name == "drop")
        .map(|f| f.id)
        .collect();
    assert_eq!(drop_ids.len(), 1, "one drop() in the program");
    functions
        .iter()
        .find(|f| f.name == function)
        .unwrap_or_else(|| panic!("{function} is lowered"))
        .cfg
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| {
            matches!(i, IrInstruction::CallDirect { func_id, .. } if drop_ids.contains(func_id))
        })
        .count()
}

#[test]
fn a_local_drop_object_is_dropped() {
    assert_eq!(drop_calls(SOURCE, "local"), 1);
}

#[test]
fn a_register_that_held_a_drop_object_in_another_function_is_not_dropped() {
    assert_eq!(drop_calls(SOURCE, "holder"), 0);
}
