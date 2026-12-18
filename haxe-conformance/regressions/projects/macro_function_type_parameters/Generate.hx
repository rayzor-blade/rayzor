import haxe.macro.Context;
import haxe.macro.Expr;

class Generate {
    public static function build():Array<Field> {
        var added = macro class {
            public function ident<T>(value:T):T return value;
            public function fetch(table:Map<String, Int>):{ var count:Int; var label:String; } {
                var present = true;
                function missing<T>(name:String):T {
                    return this.fail("missing " + name);
                }
                return {
                    count: if (present) table.get("n") else missing("n"),
                    label: if (present) "seen" else missing("label")
                };
            }
        };
        return Context.getBuildFields().concat(added.fields);
    }
}
