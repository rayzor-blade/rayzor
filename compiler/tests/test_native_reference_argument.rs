use compiler::pipeline::HaxeCompilationPipeline;

fn marked_registers(source: &str) -> usize {
    let mut pipeline = HaxeCompilationPipeline::new();
    let result = pipeline.compile_file("Main.hx", source);
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    result
        .mir_modules
        .iter()
        .flat_map(|m| m.functions.values())
        .find(|f| f.name == "main")
        .expect("main is lowered")
        .native_reference_regs
        .len()
}

#[test]
fn a_native_handle_at_a_type_parameter_is_marked() {
    let marked = marked_registers(
        r#"
import sys.net.Socket;

class Reg {
    public var items:Array<Socket> = [];
    public function new() {}
    public function register<T:Socket>(socket:T):T {
        items.push(socket);
        return socket;
    }
}

class Main {
    static function main() {
        var r = new Reg();
        r.register(new Socket());
    }
}
"#,
    );
    assert_eq!(marked, 1);
}

#[test]
fn a_user_object_at_a_type_parameter_is_not_marked() {
    let marked = marked_registers(
        r#"
class Plain {
    public function new() {}
}

class Reg {
    public var items:Array<Plain> = [];
    public function new() {}
    public function register<T:Plain>(item:T):T {
        items.push(item);
        return item;
    }
}

class Main {
    static function main() {
        var r = new Reg();
        r.register(new Plain());
    }
}
"#,
    );
    assert_eq!(marked, 0);
}
